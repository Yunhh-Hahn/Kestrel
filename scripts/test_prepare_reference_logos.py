"""Deterministic logo preprocessing contracts; synthetic pixels only."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from PIL import Image,ImageDraw
from prepare_reference_logos import prepare,digest

class LogoPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name).resolve()
    def gallery(self,rows):
        path=self.root/'gallery.json';path.write_text(json.dumps({'references':rows}));return path
    def ref(self,name,mode='RGBA',foreground=(0,0,0,255)):
        path=self.root/(name+'.png');image=Image.new(mode,(8,8),(0,0,0,0)if mode=='RGBA'else'white')
        ImageDraw.Draw(image).rectangle((2,2,5,5),fill=foreground);image.save(path);image.close()
        return {'name':name,'kind':'logo','file':str(path),'sha256':digest(path),'source_id':'a'*64,'source_url':'https://example.org/logo'}
    def test_black_white_and_palette_alpha_preserve_visible_shapes(self):
        black=self.ref('black');white=self.ref('white',foreground=(255,255,255,255))
        path=self.root/'palette.png';image=Image.new('P',(8,8),0);image.putpalette([0,0,0,255,255,255]+[0]*762)
        ImageDraw.Draw(image).rectangle((2,2,5,5),fill=1);image.save(path,transparency=0);image.close()
        palette=dict(black,name='palette',file=str(path),sha256=digest(path))
        black.update(embedding_file='/stale.npz',embedding_sha256='old',boxes=[[0,0,8,8]],width=8,height=8,feature_index=0)
        original=json.loads(json.dumps([black,white,palette]));sourcehash={r['file']:digest(r['file'])for r in original}
        gallery=self.gallery(original);output=self.root/'derived';report=prepare(gallery,output)
        saved=json.loads((output/'gallery.json').read_text())['references'];self.assertEqual(report['transformed_references'],3)
        for row,foreground in zip(saved,[(0,0,0),(255,255,255),(255,255,255)]):
            with Image.open(output/row['file'])as image:
                self.assertEqual(image.mode,'RGB');self.assertEqual(image.getpixel((0,0)),(128,128,128));self.assertEqual(image.getpixel((3,3)),foreground)
            self.assertEqual(digest(output/row['file']),row['sha256']);self.assertEqual(row['source_id'],'a'*64)
            self.assertEqual(row['source_url'],'https://example.org/logo');self.assertIn('original_reference_identity',row['logo_preparation'])
            self.assertFalse(set(row)&{'embedding_file','embedding_sha256','boxes','width','height','feature_index'})
        self.assertEqual(sourcehash,{p:digest(p)for p in sourcehash});self.assertEqual(json.loads(gallery.read_text())['references'],original)
    def test_opaque_and_nonlogo_remain_original_paths(self):
        opaque=self.ref('opaque','RGB',(0,0,0));booth=self.ref('booth');booth['kind']='booth'
        output=self.root/'output';report=prepare(self.gallery([opaque,booth]),output)
        self.assertEqual(report['transformed_references'],0);self.assertFalse((output/'assets').exists())
        self.assertEqual(json.loads((output/'gallery.json').read_text())['references'],[opaque,booth])
    def test_derived_logo_retains_original_source_exclusion_without_supplied_id(self):
        row=self.ref('source');del row['source_id'];output=self.root/'derived'
        prepare(self.gallery([row]),output)
        saved=json.loads((output/'gallery.json').read_text())['references'][0]
        self.assertEqual(saved['source_id'],row['sha256'])
        self.assertNotEqual(saved['sha256'],row['sha256'])
    def test_invalid_blank_mismatch_and_existing_or_symlink_output(self):
        row=self.ref('logo');gallery=self.gallery([dict(row,sha256='b'*64)])
        with self.assertRaisesRegex(ValueError,'SHA256'):prepare(gallery,self.root/'badsha')
        for name,color in [('transparent',(0,0,0,0)),('blank',(128,128,128,128))]:
            path=self.root/(name+'.png');Image.new('RGBA',(4,4),color).save(path);gallery=self.gallery([dict(row,file=str(path),sha256=digest(path))])
            with self.assertRaises(ValueError):prepare(gallery,self.root/name)
            self.assertFalse((self.root/name).exists())
        gallery=self.gallery([row]);existing=self.root/'exists';existing.mkdir()
        with self.assertRaises(ValueError):prepare(gallery,existing)
        link=self.root/'link';link.symlink_to(existing,target_is_directory=True)
        with self.assertRaises(ValueError):prepare(gallery,link/'escaped')
        with self.assertRaises(ValueError):prepare(gallery,link)
        self.assertFalse((existing/'escaped').exists())

if __name__=='__main__':unittest.main()
