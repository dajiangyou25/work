# consumers.py

import json
from channels.generic.websocket import AsyncWebsocketConsumer


class CalculationConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        # 接受WebSocket连接
        await self.accept()

        # 这里可以添加身份验证逻辑

        # 连接成功后，可以发送一条消息给客户端
        await self.send(text_data=json.dumps({
            'status': 'connected',
            'message': 'WebSocket连接已建立'
        }))

    async def disconnect(self, close_code):
        # 处理断开连接
        pass

    async def receive(self, text_data):
        # 处理从客户端接收的消息
        text_data_json = json.loads(text_data)

        # 这里可以根据客户端发送的消息进行相应处理
        # 例如，启动一个计算任务，然后发送进度更新

        # 示例：发送计算进度
        await self.send(text_data=json.dumps({
            'status': 'progress',
            'progress': 50,  # 示例进度值
            'message': '计算进行中...'
        }))