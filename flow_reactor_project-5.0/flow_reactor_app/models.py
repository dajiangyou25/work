# flow_reactor_app/models.py
from django.db import models

class ReactorData(models.Model):
    """反应器数据模型，用于保存历史记录"""
    input_data = models.JSONField()
    result_data = models.JSONField()
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"ReactorData #{self.id} - {self.timestamp}"