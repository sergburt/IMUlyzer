"""Create isolated build venvs from explicit, hashed installed-file seeds.

Local maintenance tool; no app/session activation, runtime registration or model
inference. Reuses retained custom native builds without claiming upstream wheel
provenance. Do not copy the resulting venvs as portable runtimes.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name as canon

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n',encoding='utf-8')
def lookup(site):return {canon(d.metadata['Name']):d for d in md.distributions(path=[str(site)])}
def closure(reqs,available):
    pending=[Requirement(x) for x in reqs]; selected={}; seen={}
    while pending:
        req=pending.pop(0)
        if req.marker and not req.marker.evaluate({'extra':''}):continue
        name=canon(req.name)
        if name not in available:raise ValueError(f'Missing seed dependency {req}')
        d=available[name]
        if req.specifier and not req.specifier.contains(d.version,prereleases=True):raise ValueError(f'{req}: seed is {d.version}')
        extras=set(req.extras)|{''}; old=seen.get(name,set())
        if extras<=old:continue
        seen[name]=old|extras;selected[name]=d
        for text in d.requires or []:
            child=Requirement(text)
            if not child.marker or any(child.marker.evaluate({'extra':e}) for e in seen[name]):
                child.marker=None;pending.append(child)
    return selected

def stage(name,reqs,available,out,base_python,resume=False):
    chosen=closure(reqs,available); env=out/'environments'/name
    if resume and (out/f'{name}-seed-manifest.json').exists():
        previous=json.loads((out/f'{name}-seed-manifest.json').read_text())
        assert previous['components']==[{'name':k,'version':d.version} for k,d in sorted(chosen.items())]
        for row in previous['files']:
            assert digest(env/'Lib/site-packages'/row['path'])==row['sha256']
        print(f'{name}: completed seed reverified',flush=True)
        return previous
    if env.exists():
        if not resume or not (env/'pyvenv.cfg').is_file():raise FileExistsError(env)
        assert 'include-system-site-packages = false' in (env/'pyvenv.cfg').read_text()
    else:
        subprocess.run([str(base_python),'-I','-m','venv','--without-pip',str(env)],check=True)
    dest=env/'Lib/site-packages'; rows=[]; skips=[]; owners={}; hooks=[]
    for key,d in sorted(chosen.items()):
        site=Path(d.locate_file('')).resolve()
        for record in d.files or []:
            src=Path(d.locate_file(record)).resolve()
            if not src.is_relative_to(site) or '__pycache__' in src.parts or src.suffix in ('.pyc','.pyo'):
                continue
            rel=src.relative_to(site).as_posix()
            if not src.is_file():
                skips.append({'component':key,'path':rel,'reason':'absent in retained seed'})
                continue
            if src.suffix=='.pth':
                text=src.read_text(encoding='utf-8')
                # The setuptools standard hook is local to this environment.
                if src.name!='distutils-precedence.pth' or '_distutils_hack' not in text:
                    raise ValueError(f'Unreviewed path hook: {src}')
                hooks.append({'path':rel,'content':text})
            target=dest/rel
            if rel in owners and owners[rel]!=key and digest(target)!=digest(src):raise ValueError(f'Conflicting owner: {rel}')
            owners[rel]=key;target.parent.mkdir(parents=True,exist_ok=True)
            h=digest(src)
            if not target.exists() or digest(target)!=h:shutil.copy2(src,target)
            if digest(target)!=h:raise ValueError(f'Copy mismatch {target}')
            rows.append({'path':rel,'component':key,'sha256':h,'bytes':target.stat().st_size,'seed':str(src)})
    # Build venv scripts are fresh; copied old console entry points are intentionally excluded.
    manifest={'environment':name,'mode':'hash-verified RECORD file seed, not original upstream wheels',
              'python':str(env/'Scripts/python.exe'),'requirements':reqs,
              'components':[{'name':k,'version':d.version} for k,d in sorted(chosen.items())],
              'files':rows,'missing_record_entries':skips,'reviewed_pth':hooks}
    write(out/f'{name}-seed-manifest.json',manifest)
    (out/'locks'/f'{name}.txt').write_text('\n'.join(f'{k}=={d.version}' for k,d in sorted(chosen.items()))+'\n',encoding='utf-8')
    print(f'{name}: {len(chosen)} distributions, {len(rows)} seeded files',flush=True)
    return manifest

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',action='store_true');args=p.parse_args()
    app=Path(__file__).resolve().parents[1];out=args.output.resolve()
    if out.exists() and not (args.resume and (out/'application-source-before.json').is_file()):raise FileExistsError('New output directory required')
    out.mkdir(parents=True,exist_ok=True);(out/'locks').mkdir(exist_ok=True);(out/'environments').mkdir(exist_ok=True)
    if shutil.disk_usage(out).free<18_000_000_000:raise ValueError('Need 18 GB free for preparation')
    original=app/'artifacts/license-release-audit-20260930/venv/Lib/site-packages'
    candidates=app/'artifacts/neural-release-candidate-20260930/profiles'
    app_avail=lookup(original)
    # Supplement build-only packages from metadata-selected current locations;
    # retained reviewed application distributions always take precedence.
    for d in md.distributions():
        if d.metadata.get('Name'):app_avail.setdefault(canon(d.metadata['Name']),d)
    pyproject=tomllib.loads((app/'pyproject.toml').read_text(encoding='utf-8'))
    project=pyproject['project'];extras=project['optional-dependencies']
    reqs=project['dependencies']+extras['orientation']+extras['model3d']+extras['test']+[
        'pip==25.0.1','setuptools==84.0.0','wheel==0.46.3','hatchling==1.32.0',
        'pyinstaller==6.22.2','pyinstaller-hooks-contrib==2026.7']
    # Native package uses the previously reviewed local IPP-free build.
    reqs=[x if not x.startswith('opencv-python') else 'opencv-python==4.14.0.94+imulyzer.ippfree1' for x in reqs]
    before={str(p.relative_to(app)):digest(p) for p in (app/'src').rglob('*.py')}
    if (out/'application-source-before.json').exists():assert json.loads((out/'application-source-before.json').read_text())==before
    else:write(out/'application-source-before.json',before)
    manifests=[stage('application',reqs,app_avail,out,Path(sys.executable),args.resume)]
    for profile in ('torch','jax'):
        site=candidates/profile/'python/Lib/site-packages'; avail=lookup(site)
        # Every declared profile component, excluding package managers/model extras,
        # is explicit in the retained curated candidate.
        req=[f'{k}=={d.version}' for k,d in sorted(avail.items()) if k not in ('cotracker','pip','setuptools','tapnet')]
        # pip/packaging are build-environment tools, never assumed worker shipment.
        for key in ('pip','packaging'):avail[key]=app_avail[key]
        # Torch's metadata requires setuptools<82. Keep the registered worker's
        # pinned 78.1.0 here rather than the application's build-only 84.0.0.
        installed=json.loads((app/f'artifacts/full-packaging-inventory-20261101/dependencies-{profile}.json').read_text())
        host=lookup(Path(installed['prefix'])/'Lib/site-packages')
        if 'setuptools' in host:avail['setuptools']=host['setuptools']
        req+=['pip==25.0.1','packaging==26.0']
        manifest=stage(profile,req,avail,out,Path(sys.executable),args.resume)
        source=candidates/profile/'tapnet'
        target=out/'upstream'/profile/'tapnet';shutil.copytree(source,target)
        manifests.append(manifest)
    write(out/'environment-plan.json',{'status':'created; checks pending','environments':[m['environment'] for m in manifests],
          'project_version':project['version'],'base_python':sys.version,'venvs_are_not_portable':True})
    assert before=={str(p.relative_to(app)):digest(p) for p in (app/'src').rglob('*.py')}
    print('Created three isolated venvs; no study or runtime registration changed.',flush=True)
if __name__=='__main__':main()
