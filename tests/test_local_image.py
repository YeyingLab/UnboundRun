import json
import unittest
from unittest.mock import patch

import httpx
from PIL import Image

from web_demo.backend.local_image import LocalImage
from web_demo.image_backend.server import make_prompt


class LocalImageTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_two_image_request_and_status(self):
        requests=[]
        def handle(request):
            requests.append(request)
            if request.url.path=='/health':
                return httpx.Response(200,json={'status':'ready','provider':'local_qwen','steps':8})
            return httpx.Response(200,json={'image_data':'png','image':'/artifacts/generated.png','steps':8})
        api=LocalImage(lambda **kw:httpx.AsyncClient(transport=httpx.MockTransport(handle),**kw))
        with patch.dict('os.environ',{'QWEN_LOCAL_URL':'http://127.0.0.1:17861'}):
            health=await api.status()
            result=await api.generate(Image.new('RGB',(64,32)),Image.new('RGB',(32,48)),'deep sea',42)
        self.assertEqual(health['steps'],8)
        self.assertEqual(result['steps'],8)
        self.assertEqual(str(requests[-1].url),'http://127.0.0.1:17861/generate')
        self.assertNotIn('authorization',requests[-1].headers)
        payload=json.loads(requests[-1].content)
        self.assertTrue(payload['scene'].startswith('data:image/png;base64,'))
        self.assertTrue(payload['reference'].startswith('data:image/png;base64,'))
        self.assertEqual(payload['seed'],42)

    async def test_worker_busy_and_offline_have_useful_messages(self):
        def handle(request):
            return httpx.Response(409,json={'detail':'另一张首帧正在生成'})
        api=LocalImage(lambda **kw:httpx.AsyncClient(transport=httpx.MockTransport(handle),**kw))
        health=await api.status()
        self.assertEqual(health['status'],'offline')
        with self.assertRaisesRegex(ValueError,'另一张首帧'):
            await api.generate(Image.new('RGB',(32,32)),None,'ice',0)

    def test_prompt_assigns_scene_and_identity_roles(self):
        prompt=make_prompt('地狱',True)
        self.assertIn('<image1>',prompt)
        self.assertIn('<image2>',prompt)
        self.assertIn('背对镜头',prompt)
        self.assertIn('地狱',prompt)

    async def test_upload_accepts_large_first_frame_form_part(self):
        from parkour_demo.backend.server import app,state
        with patch.dict(state,{'status':'loading'}):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test')as client:
                response=await client.post('/api/video',data={'first_frame':'x'*(2*1024*1024)},
                                           files={'video':('clip.mp4',b'video','video/mp4')})
        self.assertEqual(response.status_code,409)
