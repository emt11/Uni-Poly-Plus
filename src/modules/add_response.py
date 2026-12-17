"""Matched ADD256 fine-tuning controls with a native clean alignment branch."""
import torch
from torch import nn
from torch_geometric.utils import softmax

from src.modules.compact_attention import CompactFT, EdgeAttention, WIDTH
from src.modules.add_response_fusion import DescriptorFusion
from src.modules import ua3d_base_ptmid_r1 as mid


class ResidualAttention(EdgeAttention):
    def __init__(self, old):
        nn.Module.__init__(self)
        if not old.add:
            raise ValueError('expected additive scores')
        self.add, self.qkv, self.dropout = True, old.qkv, old.dropout
        self.gamma = nn.Parameter(torch.zeros(8))

    def forward(self, states, source, target, bias):
        q, k, v = self.qkv(states).reshape(-1, 3, 8, 32).unbind(1)
        x, y = q[source].float(), k[target].float()
        additive = torch.tanh(x+y).sum(-1) * WIDTH**-.5
        score = additive + self.gamma * ((x*y).sum(-1) * 32**-.5)
        att = softmax(score + bias.float(), target, num_nodes=len(states)).to(v)
        return torch.zeros_like(v).index_add(0, target, self.dropout(att)[:,:,None]*v[source]).reshape(-1, WIDTH)


class AddResponse(CompactFT):
    def __init__(self, cfg, pt=None, head=None):
        super().__init__('ADD256')
        if head is not None or pt is not None:
            historical = cfg['source'] in ('F','R')
            schema = 'ua3d-opt-26-native-pt-r1' if historical else 'add-response-add256-pt-r1'
            if (pt['schema'], pt['arm'], pt['step'], pt['seed']) != (schema,'ADD256',10000,cfg['pt_seed']):
                raise ValueError('wrong PT source')
            if (head['plan'], head['task'], head['fold'], head['seed']) != (
                    mid.source.PLAN, cfg['task'], cfg['fold'], cfg['head_seed']):
                raise ValueError('wrong FT head')
            params = {k:v for k,v in pt['state_dict'].items() if not k.startswith(('atom_head.','line_head.'))}
            params.update({'fusion.'+k:v for k,v in pt['ft_fusion_state'].items()})
            params.update({'head.'+k:v for k,v in head['state_dict'].items()})
            mid.native.strict_module_state(self, params)
        if dict(self.ft, phead=cfg['ft']['phead']) != cfg['ft'] or not isinstance(self.head[2], nn.Dropout):
            raise ValueError('FT recipe changed')
        self.ft['phead'] = self.head[2].p = cfg['ft']['phead']
        if cfg['arm'] == 'Q30':
            for block in (*self.o8.layers, *self.encoder3d.layers):
                block.attention = ResidualAttention(block.attention)
        if cfg['features']:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(cfg['descriptor_seed'])
                self.descriptor = DescriptorFusion()
            self.pooled = cfg['arm'].startswith('G')

    def bind_features(self, values, available, ds):
        self.rows = dict(zip(ds.smiles, ds.indices, strict=True))
        if len(self.rows) != len(ds.indices):
            raise ValueError('ambiguous feature join')
        self.features, self.mask = values, available

    def predict(self, batch):
        if not hasattr(self, 'descriptor'):
            return super().predict(batch)
        z, atoms, _ = self.encode_modalities(batch)
        rows = [self.rows[name] for name in batch.identity]
        mask = self.mask[rows]
        if not torch.equal(mask[:,1], batch.availability[:,1]):
            raise ValueError('descriptor geometry availability differs from the native graph')
        pooled = self.descriptor(atoms, batch.two_d.canonical_graph_index, self.features[rows], mask, self.pooled)
        fused, weights = self.fuse([self.A2(self.norm2(pooled)), z[1], z[2]], batch.availability)
        if not torch.isfinite(fused).all() or not torch.isfinite(weights).all():
            raise FloatingPointError('nonfinite descriptor fusion')
        return self.head(fused).view(-1), weights, z
