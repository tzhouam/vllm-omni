import ast, io, hashlib, json, pathlib, subprocess, tokenize
import yaml, sys
old, new = sys.argv[1:3]
def source(sha, path):
    return subprocess.check_output(['git', 'show', f'{sha}:{path}']) if sha != 'local' else pathlib.Path(path).read_bytes()
def shape(code):
    tree = ast.parse(code, type_comments=True)
    for item in tree.type_ignores:
        item.lineno = 0
    return ast.dump(tree, include_attributes=False)
def tokens(code):
    return [(t.type, t.string) for t in tokenize.tokenize(io.BytesIO(code).readline)
            if t.type not in (tokenize.COMMENT, tokenize.NL)]
def directives(code):
    return [t.string for t in tokenize.tokenize(io.BytesIO(code).readline)
            if t.type==tokenize.COMMENT and any(mark in t.string.lower() for mark in
            ('noqa','type:', 'spdx-', 'fmt:', 'pragma:', 'isort:', 'ruff:', 'pylint:', '#!'))]
report = {'run_source':old, 'candidate':new, 'checks':{}}
for path in subprocess.check_output(['git','diff','--name-only','1e05acbfd6048191cfbb8e135302a798a09850fe',old],text=True).splitlines():
    l, r = source(old, path), source(new, path)
    if path.endswith('.py'):
        assert shape(l) == shape(r), path
        assert tokens(l) == tokens(r), path
        assert directives(l) == directives(r), path
        verified = 'identical Python AST, non-comment tokens and directives'
    elif path.endswith('.yaml'):
        assert yaml.safe_load(l)==yaml.safe_load(r)
        verified = 'identical parsed YAML'
    else:
        assert path == 'recipes/TaoLiveAIGC/TaoMate-R1.md'
        continue
    report['checks'][path] = {'check':verified,'before':hashlib.sha256(l).hexdigest(),'after':hashlib.sha256(r).hexdigest()}
print(json.dumps(report,indent=2))
