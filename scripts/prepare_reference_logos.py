"""Derive opaque neutral-gray logo references without changing supplied assets."""
import argparse
import copy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil

from PIL import Image,ImageOps

GRAY=(128,128,128)
TRANSFORM='EXIF transpose; RGBA alpha composite over RGB(128,128,128); opaque RGB PNG v1'

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare(gallery,output):
    gallery=Path(gallery).resolve(strict=True);output=Path(output).expanduser().absolute()
    if output.exists()or output.is_symlink():raise ValueError('Output must be a new directory.')
    if any(parent.is_symlink()for parent in output.parents):raise ValueError('Output ancestors must not be symlinks.')
    supplied=json.loads(gallery.read_text());references=supplied.get('references')
    if not isinstance(references,list)or not references:raise ValueError('Gallery needs a nonempty references list.')
    prepared=[];records=[];assets={}
    for original in references:
        if original.get('kind')not in ('logo','booth')or not isinstance(original.get('name'),str)or not original['name']:
            raise ValueError('References require a name and logo or booth kind.')
        source=(gallery.parent/original['file']).resolve(strict=True)
        if not source.is_file():raise ValueError('Reference asset must be a file.')
        sha=digest(source)
        if original.get('sha256',sha)!=sha:raise ValueError('Reference source bytes differ from the declared SHA256.')
        row=copy.deepcopy(original);row.update(file=str(source),sha256=sha)
        record={'name':row['name'],'kind':row['kind'],'source_file':str(source),'source_bytes_sha256':sha,'transformed':False}
        if row['kind']=='logo':
            with Image.open(source)as opened:
                oriented=ImageOps.exif_transpose(opened)
                rgba=oriented.convert('RGBA')
                try:
                    alpha=rgba.getchannel('A')
                    try:minimum,maximum=alpha.getextrema()
                    finally:alpha.close()
                    if minimum<255:
                        if maximum==0:raise ValueError('Logo is fully transparent: '+str(source))
                        background=Image.new('RGBA',rgba.size,(*GRAY,255))
                        try:
                            background.alpha_composite(rgba);composited=background.convert('RGB')
                        finally:background.close()
                        try:
                            if all(low==high for low,high in composited.getextrema()):
                                raise ValueError('Composited logo has no visible variation: '+str(source))
                            buffer=BytesIO();composited.save(buffer,format='PNG');data=buffer.getvalue()
                            derived=hashlib.sha256(data).hexdigest();relative='assets/'+derived+'.png';assets[relative]=data
                            for field in list(row):
                                if any(word in field.casefold()for word in ('embedding','feature','cache','vector'))or field in {
                                        'boxes','box','bbox_xyxy','crop_box','width','height','crop_settings','crop_count','crop_xyxy_pixels','normalized_crop','original_EXIF_size','EXIF_orientation','coordinate_space','model','model_revision','preprocess','runtime'}:
                                    row.pop(field)
                            provenance={'transform':TRANSFORM,'background_rgb':list(GRAY),'source_file':str(source),
                                'source_bytes_sha256':sha,'output_sha256':derived,'dimensions':list(composited.size),
                                'original_reference_identity':{k:copy.deepcopy(original[k])for k in ('name','kind','file','sha256','source_id')if k in original}}
                            row.update(file=relative,sha256=derived,logo_preparation=provenance)
                            # Keep the original image excluded if it also appears among targets.
                            if not row.get('source_id'):row['source_id']=sha
                            record.update(transformed=True,**provenance)
                        finally:composited.close()
                finally:
                    rgba.close()
                    if oriented is not opened:oriented.close()
        prepared.append(row);records.append(record)
    result=copy.deepcopy(supplied);result['references']=prepared
    report={'schema':'reference-logo-preparation-v1','input_gallery':str(gallery),'input_gallery_sha256':digest(gallery),
        'transform':TRANSFORM,'transformed_references':sum(r['transformed']for r in records),'references':records,
        'source_assets_modified':False,'original_photos_copied':False,'script_sha256':digest(__file__)}
    # Validate all assets before creating the exclusively owned output or publishing a gallery.
    output.parent.mkdir(parents=True,exist_ok=True);output.mkdir()
    try:
        for relative,data in assets.items():
            path=output/relative;path.parent.mkdir(exist_ok=True)
            with path.open('xb')as handle:handle.write(data)
        with (output/'report.json').open('x')as handle:json.dump(report,handle,indent=2);handle.write('\n')
        with (output/'gallery.json').open('x')as handle:json.dump(result,handle,indent=2);handle.write('\n')
    except BaseException:
        shutil.rmtree(output);raise
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gallery',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(prepare(args.gallery,args.output),indent=2))

if __name__=='__main__':main()
