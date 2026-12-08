"""Expand a reviewed combination design without loading models or experiment data."""

import math
import re


BASE = 'BASE'
FOLDS = 35
FT_UPDATES = 56_000
TEST_ROWS = 5_875
PT_UPDATES = 10_000
PT_PRESENTATIONS = 10_080_000
POSITIVE_GAIN_THRESHOLD = 0.003


def _identifiers(values, location):
    if (not isinstance(values, list) or
            any(not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', value)
                or value == BASE for value in values)):
        raise ValueError(f'{location}: expected a list of identifiers other than {BASE}')
    if len(set(values)) != len(values):
        raise ValueError(f'{location}: repeated identifier')
    return tuple(values)


def _evidence(screen, component, spec):
    item, candidate, control = (spec[k] for k in ('item', 'candidate', 'control'))
    side = spec.get('evidence_side', 'candidate')
    if side not in ('candidate', 'control'):
        raise ValueError(f'{component}: expected candidate or control evidence side')
    if spec['role'] == 'candidate' and side != 'candidate':
        raise ValueError(f'{component}: a positive candidate must use the candidate side')
    contrast = f'{candidate}-{control}'
    record = screen['items'].get(item, {})
    pair = record.get('registered_pairs', {}).get(contrast, {})
    delta = pair.get('macro_difference')
    if (record.get('complete_formal') is not True or pair.get('candidate') != candidate or
            pair.get('control') != control or not isinstance(delta, (int, float)) or
            isinstance(delta, bool) or not math.isfinite(delta) or
            pair.get('positive') is not (delta > POSITIVE_GAIN_THRESHOLD)):
        raise ValueError(f'{component}: invalid or incomplete registered pair {item}/{contrast}')
    if spec['role'] == 'candidate' and not pair['positive']:
        raise ValueError(f'{component}: registered pair {item}/{contrast} has no positive gain '
                         f'(requires Δmacro R² > {POSITIVE_GAIN_THRESHOLD:g})')
    return dict(item=item, candidate=candidate, control=control, evidence_side=side, arm=pair[side], delta_macro=delta,
                primary=(record.get('candidate'), record.get('control')) == (candidate, control))


def _check_recipe(recipe, components, location):
    preceding = []
    for component in recipe:
        if component not in components:
            raise ValueError(f'{location}: unknown component {component}')
        parent = components[component]['parent']
        if tuple(entry for entry in preceding if entry in parent) != parent:
            raise ValueError(f'{location}: {component} requires ordered parent {list(parent)}')
        preceding.append(component)


def _contrast(candidate, control):
    return dict(candidate=candidate, control=control)


def _budget(pt_sources, arms):
    return dict(pt_runs=pt_sources, pt_updates=pt_sources * PT_UPDATES,
                pt_presentations=pt_sources * PT_PRESENTATIONS,
                fine_tunes=arms * FOLDS, ft_updates=arms * FT_UPDATES,
                formal_tests=arms * FOLDS, test_rows=arms * TEST_ROWS)


def build_matrix(screen, design):
    """Draft arms, contrasts and budgets from explicitly reviewed recipes.

    Each component specifies its screened item/candidate/control, phase (pt/ft),
    role (candidate/prerequisite) and ordered parent component IDs. A prerequisite
    may select the control arm of the registered pair with evidence_side='control'.
    The reported delta always describes the whole pair. A branch lists compatible
    components in order and simultaneous removals as lists of IDs. The pt_sources
    mapping names each exact nonempty ordered sequence of PT components. Empty PT
    recipes share the retrained BASE endpoint. Draft budgets use one standard
    independent FT trajectory and one formal TEST per new arm and fold. Any shared
    trajectories require explicit registration in the final experiment design.
    """
    components = {}
    _identifiers(list(design['components']), 'components')
    for component, spec in design['components'].items():
        if spec['phase'] not in ('pt', 'ft') or spec['role'] not in ('candidate', 'prerequisite'):
            raise ValueError(f'{component}: unknown phase or role')
        components[component] = dict(phase=spec['phase'], role=spec['role'],
                                     parent=_identifiers(spec['parent'], f'{component} parent'),
                                     evidence=_evidence(screen, component, spec))
    for component, spec in components.items():
        _check_recipe((*spec['parent'], component), components, component)
        if spec['phase'] == 'pt' and any(components[p]['phase'] != 'pt' for p in spec['parent']):
            raise ValueError(f'{component}: PT cannot depend on an FT component')
    parents = {parent for spec in components.values() for parent in spec['parent']}
    for component, spec in components.items():
        if spec['role'] == 'prerequisite' and component not in parents:
            raise ValueError(f'{component}: prerequisite has no dependent component')

    pt_sources = {(): BASE}
    _identifiers(list(design['pt_sources']), 'PT sources')
    for source, values in design['pt_sources'].items():
        recipe = _identifiers(values, f'PT source {source}')
        _check_recipe(recipe, components, f'PT source {source}')
        if recipe in pt_sources or any(components[c]['phase'] != 'pt' for c in recipe):
            raise ValueError(f'{source}: expected a unique nonempty PT recipe')
        pt_sources[recipe] = source

    arms = {}

    def add_arm(recipe):
        arm = '+'.join((BASE, *recipe))
        if arm not in arms:
            _check_recipe(recipe, components, arm)
            pt = tuple(c for c in recipe if components[c]['phase'] == 'pt')
            if pt not in pt_sources:
                raise ValueError(f'{arm}: no registered PT source for {list(pt)}')
            arms[arm] = dict(components=list(recipe), pt_source=pt_sources[pt])
        return arm

    add_arm(())
    singles = {}
    branches = {}
    used = set()
    _identifiers([spec['id'] for spec in design['branches']], 'branches')
    for spec in design['branches']:
        branch = spec['id']
        sequence = _identifiers(spec['sequence'], f'{branch} sequence')
        _check_recipe(sequence, components, branch)
        candidates = tuple(c for c in sequence if components[c]['role'] == 'candidate')
        if not candidates:
            raise ValueError(f'{branch}: a branch requires a positive candidate')
        required = {parent for component in sequence for parent in components[component]['parent']}
        if set(sequence) - set(candidates) - required:
            raise ValueError(f'{branch}: unused prerequisites in the branch')
        used.update(sequence)
        chain = [add_arm(sequence[:end]) for end in range(len(sequence) + 1)]
        final = chain[-1]
        for component in candidates:
            parent = components[component]['parent']
            singles[component] = _contrast(add_arm((*parent, component)), add_arm(parent))

        ablations = []
        removed_sets = set()
        for values in spec['removals']:
            removed = frozenset(_identifiers(values, f'{branch} removal'))
            if not removed or not removed.issubset(sequence) or removed in removed_sets:
                raise ValueError(f'{branch}: invalid or repeated removal {values}')
            removed_sets.add(removed)
            retained = tuple(c for c in sequence if c not in removed)
            ablations.append(dict(removed=[c for c in sequence if c in removed],
                                  **_contrast(final, add_arm(retained))))
        if len(candidates) > 2 and not ablations:
            raise ValueError(f'{branch}: register key removals for the full combination')

        result = dict(sequence=list(sequence), chain=chain,
                      increments=[_contrast(next_arm, earlier) for earlier, next_arm in zip(chain, chain[1:])],
                      overall=_contrast(final, BASE), ablations=ablations)
        if len(candidates) == 2:
            first, second = candidates
            parent = components[first]['parent']
            if components[second]['parent'] == parent and sequence == (*parent, first, second):
                control = singles[first]['control']
                only_first, only_second = (singles[c]['candidate'] for c in candidates)
                result['factorial'] = dict(control=control, singles=[only_first, only_second], combined=final,
                                           increments=[_contrast(final, only_first), _contrast(final, only_second)],
                                           interaction={final: 1, only_first: -1, only_second: -1, control: 1})
        branches[branch] = result

    if not branches or set(components) != used:
        raise ValueError(f'expected branches covering the declared components, unused: {sorted(set(components) - used)}')
    used_sources = {arm['pt_source'] for arm in arms.values()}
    if used_sources != set(pt_sources.values()):
        raise ValueError(f'unused PT sources: {sorted(set(pt_sources.values()) - used_sources)}')
    sources = {source: list(recipe) for recipe, source in pt_sources.items()}
    declarations = {name: dict(spec, parent=list(spec['parent'])) for name, spec in components.items()}
    return dict(arms=arms, components=declarations, pt_sources=sources, single_components=singles,
                branches=branches, budget=dict(basis='standard_independent_ft_per_new_arm', reused_base=_budget(1, 1),
                                               new=_budget(len(sources) - 1, len(arms) - 1)))
