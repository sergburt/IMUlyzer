"""Collect build-profile notices and version-matched source material locally.

Only creates a new evidence directory. No registration, licence acceptance,
publication, application or result changes. Metadata is not legal clearance.
"""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen
from urllib.parse import quote

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
def canon(s):return re.sub(r'[-_.]+','-',s).lower()

def main():
    p=argparse.ArgumentParser();p.add_argument('--build-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    app=Path(__file__).resolve().parents[1];build=args.build_root.resolve();out=args.output.resolve()
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    for folder in ('profiles','sources','metadata','recipes','retained-evidence'):(out/folder).mkdir()
    # Retained source archives are rehashed against their acquisition manifests.
    old=app/'artifacts/neural-release-candidate-20260930/licensing'
    pools=[app/'licensing/release-review/sources',old/'sources',old/'source-supplement/sources']
    expected={}
    def walk(obj):
        if isinstance(obj,dict):
            h=obj.get('sha256') or obj.get('published_sha256')
            fn=obj.get('archive') or obj.get('filename')
            if h and fn:expected[Path(fn).name]=h
            for k,v in obj.items():
                if isinstance(v,dict) and v.get('sha256') and k.endswith(('.zip','.gz','.xz','.bz2')):expected[k]=v['sha256']
                walk(v)
        elif isinstance(obj,list):
            for x in obj:walk(x)
    manifests=[pools[0]/'source-manifest.json',pools[1]/'source-manifest.json',old/'source-supplement/source-manifest.json',old/'source-supplement/embedded-manifest.json']
    for path in manifests:
        walk(read(path)); shutil.copy2(path,out/'retained-evidence'/f'{len(list((out/"retained-evidence").iterdir())):02d}-{path.name}')
    sources={}
    for pool in pools:
        for src in sorted(pool.iterdir()):
            if not src.name.endswith(('.zip','.tar.gz','.tar.xz','.tgz','.tar.bz2')):continue
            h=sha(src)
            if src.name in expected and expected[src.name]!=h:raise ValueError(f'Source checksum mismatch: {src}')
            target=out/'sources'/src.name
            if target.exists():
                if sha(target)!=h:raise ValueError(f'Source name collision: {src}')
                continue
            shutil.copy2(src,target)
            if sha(target)!=h:raise ValueError(f'Copy mismatch: {target}')
            sources[src.name]={'path':'sources/'+src.name,'bytes':target.stat().st_size,'sha256':h,
                'origin':'retained source collection','acquisition_manifest_match':src.name in expected}
    # Keep build recipes, original vendor terms and component mappings together.
    for src,dest in [(app/'licensing/release-review/build-recipes','recipes/application'),
                     (old/'build-recipes','recipes/neural'),(app/'licensing/terms','terms'),
                     (old/'native-notices','native-notices'),
                     (app/'licensing/release-review/non-neural-review','retained-evidence/application-native'),
                     (old/'source-supplement/embedded-notices','embedded-notices'),
                     (old/'source-supplement/native-notices','embedded-native-notices')]:
        if src.exists():shutil.copytree(src,out/dest)
    for name in ('native-origins.json','LGPL_LIBRARY_REPLACEMENT.md'):
        if (old/name).exists():shutil.copy2(old/name,out/'retained-evidence'/name)
    print(f'Reused and verified {len(sources)} source archives',flush=True)
    deadline=time.monotonic()+1800
    while not (build/'environment-plan.json').exists() or not (build/'application-installed.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Build environment creation did not finish; source copies retained.')
        time.sleep(5)
    components={}
    # Collect actual isolated environments, including build tools, without user-site leakage.
    probe=out/'collect_profile.py'
    probe.write_text('''import sys,json,importlib.metadata as m\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1])\nfrom collect_third_party import collect_distribution,copy_evidence\nout=Path(sys.argv[2]);out.mkdir()\nitems=[collect_distribution(d.metadata["Name"].lower().replace("_","-"),d,out) for d in m.distributions()]\npy=Path(sys.base_prefix)/"LICENSE.txt"\nif py.exists():copy_evidence(py,out,"python")\n(out/"inventory.json").write_text(json.dumps({"python":sys.version,"components":items},indent=2),encoding="utf-8")\n''',encoding='utf-8')
    for env in ('application','torch','jax'):
        python=build/'environments'/env/'Scripts/python.exe';folder=out/'profiles'/env
        subprocess.run([str(python),'-I',str(probe),str(app/'scripts'),str(folder)],check=True)
        for c in read(folder/'inventory.json')['components']:
            key=(canon(c['name']),c['version']);components.setdefault(key,{'name':key[0],'version':key[1],'profiles':[]})['profiles'].append(env)
    # Match explicit source mappings first, including native local variants.
    overrides={}
    for c in read(old/'source-supplement/source-manifest.json')['components']:
        if c.get('archive'):overrides[(canon(c['name']),c['version'])]=c['archive']
    for name in ('pyside6','pyside6-addons','pyside6-essentials','shiboken6'):overrides[(name,'6.11.0')]='pyside-setup-everywhere-src-6.11.0.tar.xz'
    overrides[('opencv-python','4.14.0.94+imulyzer.ippfree1')]='opencv_python-4.14.0.94.tar.gz'
    overrides[('vtk','9.6.1')]='vtk-v9.6.1.tar.gz'
    def acquire(item):
        key=(item['name'],item['version']);name,version=key
        if name=='cervical-imu-lab':return {**item,'status':'application source separate','source':'matching application source snapshot/wheel'}
        filename=overrides.get(key)
        if filename and filename in sources:return {**item,'status':'source present','source':sources[filename]['path'],'sha256':sources[filename]['sha256'],'matching_note':'Native local builds require accompanying recipes and embedded-source mappings.'}
        candidates=[fn for fn in sources if canon(fn.split('.tar')[0].removesuffix('.zip'))==canon(name+'-'+version)]
        if len(candidates)==1:
            s=sources[candidates[0]];return {**item,'status':'source present','source':s['path'],'sha256':s['sha256']}
        try:
            url=f'https://pypi.org/pypi/{quote(name)}/{quote(version)}/json'
            with urlopen(url,timeout=45) as response:meta=json.load(response)
            dump(out/'metadata'/f'{name}-{version}.json',meta)
            source=next((x for x in meta['urls'] if x['packagetype']=='sdist'),None)
            if source is None and key==('pyqtgraph','0.14.0'):
                commit='a20028b98294b9cc8770f2015a92eb342224b788'
                source={'filename':f'pyqtgraph-{commit}.tar.gz','url':f'https://codeload.github.com/pyqtgraph/pyqtgraph/tar.gz/{commit}',
                        'digests':{},'commit':commit}
            if source is None:raise ValueError('No source distribution or reviewed upstream source mapping')
            filename=source['filename'];assert Path(filename).name==filename
            target=out/'sources'/filename
            if not target.exists():
                with urlopen(source['url'],timeout=90) as response,target.open('xb') as f:shutil.copyfileobj(response,f)
            h=sha(target)
            expected_hash=source['digests'].get('sha256')
            if expected_hash and h!=expected_hash:raise ValueError('Published checksum mismatch')
            return {**item,'status':'source present','source':'sources/'+filename,'sha256':h,'bytes':target.stat().st_size,'url':source['url'],'metadata_url':url,'published_sha256_match':bool(expected_hash),'repository_commit':source.get('commit')}
        except Exception as e:return {**item,'status':'source gap','error':str(e)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:coverage=list(pool.map(acquire,components.values()))
    dump(out/'source-coverage.json',coverage);dump(out/'retained-source-inventory.json',sources)
    gaps=[r for r in coverage if r['status']=='source gap']
    dump(out/'preparation-status.json',{'profiles':3,'component_versions':len(coverage),'retained_archives':len(sources),'source_gaps':gaps,'release_cleared':False,'publication':False})
    print(json.dumps({'components':len(coverage),'source_gaps':gaps},indent=2),flush=True)
if __name__=='__main__':main()
