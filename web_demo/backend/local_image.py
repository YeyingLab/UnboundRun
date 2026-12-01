"""Loopback-only client for the isolated Qwen GPU worker."""
import base64
from io import BytesIO
import os

import httpx


def image_data(image):
    out=BytesIO();image.save(out,'PNG')
    return 'data:image/png;base64,'+base64.b64encode(out.getvalue()).decode()


class LocalImage:
    def __init__(self,client_factory=httpx.AsyncClient):
        self.client_factory=client_factory

    async def status(self):
        try:
            async with self.client_factory(timeout=2,trust_env=False)as client:
                response=await client.get(os.getenv('QWEN_LOCAL_URL','http://127.0.0.1:17861')+'/health')
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError:
            return {'configured':False,'provider':'local_qwen','model':'Qwen-Image-2.1-Turbo',
                    'status':'offline','error':'本地 Qwen 服务未启动'}

    async def generate(self,scene,portrait,style,seed,mode=None):
        payload={'scene':image_data(scene),'reference':image_data(portrait)if portrait is not None else None,
                 'style':style,'seed':seed}
        if mode is not None:
            payload['mode']=mode
        async with self.client_factory(timeout=httpx.Timeout(600,connect=5),trust_env=False)as client:
            response=await client.post(os.getenv('QWEN_LOCAL_URL','http://127.0.0.1:17861')+'/generate',json=payload)
            if response.is_error:
                raise ValueError(response.json().get('detail','本地 Qwen 生成失败'))
            return response.json()
