"""Verify and import the portable checkpoint ZIP without overwriting any model."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    a=p.parse_args(); archive=a.archive.resolve()
    sidecar=archive.with_suffix('.sha256')
    if not sidecar.is_file(): p.error('Download the matching .sha256 export file too.')
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=sidecar.read_text().strip():
            raise ValueError('ZIP checksum mismatch.')
    root=Path(__file__).resolve().parents[1]/'models'
    target=root/'indicwav2vec_weighted_control_seed42'
    if target.exists(): raise FileExistsError('Model already exists; it will not be overwritten: '+str(target))
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            path=(root/member.filename).resolve()
            if path!=target and target not in path.parents:
                raise ValueError('Unexpected ZIP path: '+member.filename)
            if (member.external_attr>>16)&0o170000==0o120000:
                raise ValueError('Symlink ZIP entry rejected.')
        if zipped.testzip() is not None: raise ValueError('Corrupt ZIP.')
        for name in ['run_protocol.json','best_epoch.json','best_model_hashes.json']:
            json.loads(zipped.read(target.name+'/'+name))
        hashes=json.loads(zipped.read(target.name+'/best_model_hashes.json'))
        for name,digest in hashes.items():
            with zipped.open(target.name+'/best_model/'+name) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
                    raise ValueError('Archived model checksum mismatch: '+name)
        root.mkdir(parents=True,exist_ok=True)
        zipped.extractall(root)
    print('Verified checkpoint imported:',target)


if __name__=='__main__': main()
