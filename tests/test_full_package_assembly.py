"""Packaging must relocate only locators and reject unsafe/mutated inputs."""
import copy
import importlib.util
from pathlib import Path
import pytest

path=Path(__file__).resolve().parents[1]/'scripts/prepare_full_package.py'
spec=importlib.util.spec_from_file_location('full_assembly',path)
assembly=importlib.util.module_from_spec(spec)
spec.loader.exec_module(assembly)

def test_locator_relocation_preserves_hashed_provenance_and_numeric_settings():
    old='D:\\private\\E3.MOV';new='measurments/video/Public/E3.MOV'
    payload={'annotation':{'source_video':old,'source_video_metadata':{'source_path':old},
        'synchronization':{'diagnostics':{'path':old},'alignment_sha256':'immutable'},
        'model3d_diagnostic':{'bundle_manifest':{'cad_asset':{'source_path':old}}},
        'tracking_backend_identity':{'path':old},'interval':[6.3,6.8]}}
    before=copy.deepcopy(payload);changes=assembly.relocate_locators(payload,{old.replace('\\','/').casefold():new},annotation=True)
    assert len(changes)==2
    assert payload['annotation']['source_video']==new
    for key in ('synchronization','model3d_diagnostic','tracking_backend_identity','interval'):
        assert payload['annotation'][key]==before['annotation'][key]

def test_only_explicit_payload_fields_are_relocated():
    old='D:/data/E1.csv';new='measurments/csv/E1.csv'
    payload={'domain':{'trial_sources':{'E1_1':{'path':old}},'timing_sensitivity':{'path':old}},'unknown':{'path':old}}
    changes=assembly.relocate_locators(payload,{old.casefold():new})
    assert len(changes)==1
    assert payload['domain']['trial_sources']['E1_1']['path']==new
    assert payload['domain']['timing_sensitivity']['path']==old
    assert payload['unknown']['path']==old

def test_path_escape_and_copy_collision_fail_before_mutation(tmp_path):
    with pytest.raises(ValueError):assembly.owned(tmp_path,'../outside')
    source=tmp_path/'source';dest=tmp_path/'dest';source.write_bytes(b'original');dest.write_bytes(b'keep')
    with pytest.raises(ValueError):assembly.cp(source,dest)
    assert dest.read_bytes()==b'keep'
    with pytest.raises(ValueError):assembly.cp(source,tmp_path/'new','0'*64)
    assert not (tmp_path/'new').exists()


@pytest.mark.parametrize('change', ['tamper', 'missing', 'extra', 'old_extension'])
def test_artwork_requires_the_exact_names_and_signed_bytes(tmp_path, change):
    main = tmp_path/'Article'
    main.mkdir()
    expected = {}
    for i in range(1, 11):
        p = main/f'Figure_{i}.tiff'
        p.write_bytes(str(i).encode())
        expected[p.name] = assembly.sha(p)
    assembly.check_tiffs(main, expected)
    target = main/'Figure_8.tiff'
    if change == 'tamper':
        target.write_bytes(b'superseded revision')
    elif change == 'missing':
        target.unlink()
    elif change == 'old_extension':
        target.rename(target.with_suffix('.tif'))
    else:
        (main/'Figure_11.TIFF').write_bytes(b'old receipt')
    with pytest.raises(ValueError, match='TIFF'):
        assembly.check_tiffs(main, expected)
