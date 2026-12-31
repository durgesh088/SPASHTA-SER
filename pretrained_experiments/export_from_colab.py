"""Run in a Drive-mounted Colab CPU kernel; no GPU or model loading needed."""
import hashlib
import json
from pathlib import Path
import zipfile

run = Path('/content/drive/MyDrive/SPASHTA/wavlm_runs/indicwav2vec_weighted_control_seed42')
export = run.parents[1]/'exports'/f'{run.name}.zip'
required = ['best_model','best_model_hashes.json','best_epoch.json','run_protocol.json']
for name in required:
    if not (run/name).exists(): raise FileNotFoundError(run/name)
def checksum(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
for name,digest in json.loads((run/'best_model_hashes.json').read_text()).items():
    if checksum(run/'best_model'/name)!=digest: raise ValueError('Model checksum mismatch: '+name)
files = list((run/'best_model').rglob('*'))+[run/name for name in [
    'best_model_hashes.json','best_epoch.json','run_protocol.json','history.json',
    'validation_predictions.json','test_metrics.json','test_predictions.json'] if (run/name).is_file()]
files = [p for p in files if p.is_file()]
export.parent.mkdir(parents=True,exist_ok=True)
temporary = export.with_suffix('.partial')
with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
    for path in files:
        print('Exporting:',path.relative_to(run),flush=True)
        archive.write(path,run.name+'/'+path.relative_to(run).as_posix())
    assert archive.testzip() is None
temporary.replace(export)
export.with_suffix('.sha256').write_text(checksum(export))
print('Download BOTH files from Google Drive:',export,export.with_suffix('.sha256'),sep='\n')
print('Training resume checkpoint last.pt excluded; original Drive run unchanged.')
