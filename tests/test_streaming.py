import copy
from io import BytesIO
import struct
import unittest

import numpy as np
from PIL import Image
import torch

from gamemaster.models.gamemaster_dit import GameMasterDiT, tiny_config
from wancond.cond import attach_cond, cat_cond
from wancond.ref import ref_cache
from parkour_demo.backend.engine import install_static_context
from parkour_demo.backend.server import unpack_chunk


class StreamingTests(unittest.TestCase):
    def test_global_reference_and_text_cache_preserve_rolling_outputs(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        original=attach_cond(GameMasterDiT(**tiny_config(),causal=True,zero_init_head=False)).eval()
        optimized=copy.deepcopy(original)
        attach_cond(optimized)
        ctx=torch.randn(1,5,4096)
        ref=torch.randn(1,1,48,1,4,4)
        caches=[]
        with torch.inference_mode():
            install_static_context(optimized,ctx)
            for model in (original,optimized):
                kv=model.init_kv_cache(kv_window=3,rope_cap=4,sink_size=1)
                ref_cache(model,kv,ref,ctx)
                kv['ref_allow']=torch.ones(1,4,4,dtype=torch.bool)
                caches.append(kv)
            caches[1]['ref_all_visible']=True
            for frame in range(7):
                x=torch.randn(1,48,1,4,4)
                cond=torch.randn_like(x)
                for time,commit in ((1000.,False),(250.,False),(0.,True)):
                    outputs=[model.forward_frame(cat_cond(x,cond),torch.tensor([time]),ctx,frame,cache,commit=commit)
                             for model,cache in zip((original,optimized),caches)]
                    torch.testing.assert_close(outputs[0],outputs[1],rtol=2e-5,atol=2e-5)
            for cache in caches:
                self.assertEqual(cache['frames_cached'],7)
                self.assertEqual(len(cache['fidx'][0]),4)
            # Identity hiding MUST restore the original masked behavior.
            caches[0]['hide']=caches[1]['hide']={6:torch.tensor([True,False,False,False])}
            outputs=[model.forward_frame(cat_cond(x,cond),torch.tensor([250.]),ctx,7,cache,commit=False)
                     for model,cache in zip((original,optimized),caches)]
            torch.testing.assert_close(outputs[0],outputs[1],rtol=2e-5,atol=2e-5)

    def test_binary_chunks_preserve_order_and_reject_corruption(self):
        jpgs=[]
        for value in (10,60,140,220):
            stream=BytesIO()
            Image.new('RGB',(32,32),(value,value,value)).save(stream,'JPEG')
            jpgs.append(stream.getvalue())
        payload=struct.pack('!4I',*[len(j)for j in jpgs])+b''.join(jpgs)
        frames=unpack_chunk(payload,(32,32))
        self.assertEqual(frames[:,0,0,0].tolist(),[10,60,140,220])
        with self.assertRaises(ValueError):
            unpack_chunk(payload[:-1],(32,32))
        with self.assertRaises(ValueError):
            unpack_chunk(payload,(64,32))



if __name__=='__main__':
    unittest.main()
