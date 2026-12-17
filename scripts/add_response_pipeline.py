"""Publish dependency edges for the predeclared four-root response validation."""
from scripts.add_response_common import ROOTS, LOG, OUT, require, write, sha256, read_json
from scripts.add_response_manifest import submit, cpu
from scripts.add_response_controller import publish


def gp_queue(stage):
    return [dict(key=f'P{parent}/{seed}/{part}',stage='ft' if stage=='fit' else 'test', devices=[gpu],
                 args=['scripts.add_response_gp',stage,'--parent-seed',str(parent),'--ft-seed',str(seed),
                       '--part',str(part),'--gpu',str(gpu)])
            for gpu,parent in enumerate(ROOTS) for seed in (42,43) for part in range(4)]


def submit_p5():
    require(all((LOG/(x+'.exit')).read_text().strip()=='0' for x in ['cpu_gp','gp-prepare','cpu_pt']),
            'GP prerequisites')
    source = OUT/'gp/input'
    expected = read_json(source/'manifest.json')
    require(sha256(source/'pt.npz')==expected['sha256'] and expected['rows']==32768,
            'O reconstruction')
    pt = [dict(key=f'O{r}',stage='pt',devices=[gpu],args=['scripts.add_response_gp','pt','--seed',
            str(r),'--gpu',str(gpu)]) for gpu,r in enumerate(ROOTS)]
    write(OUT/'gp/pt_registration.json',dict(input=expected, jobs=pt,
          code={p.name:sha256(p) for p in sorted((OUT.parents[2]/'scripts').glob('add_response_gp*.py'))},
          steps=3072,batch=256,epochs=24,loss='reconstruction + 0.25 geometry'))
    publish('pt_order',pt)
    submit('p5')
    cpu('register_gp','scripts.add_response_gp',['register'],['pt_order','freeze_p5'])
    publish('fit_gp',gp_queue('fit'),['register_gp'])
    cpu('freeze_gp','scripts.add_response_gp',['freeze'],['fit_gp'])
    publish('test_gp',gp_queue('test'),['freeze_gp'])
    cpu('audit_gp','scripts.add_response_gp',['audit'],['test_gp'])


if __name__=='__main__':
    submit_p5()
