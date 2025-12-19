# reactor_app/models.py
from django.db import models
import uuid

# 确保这个文件名为 models.py（小写），且没有其他同名文件

class ReactorData(models.Model):
    id = models.UUIDField(
        primary_key=True,
        default=uuid.uuid4,
        editable=False,
        verbose_name="记录ID"
    )
    input_data = models.JSONField(
        verbose_name="反应器输入参数"
    )
    result_data = models.JSONField(
        verbose_name="拟合计算结果"
    )
    timestamp = models.DateTimeField(
        auto_now_add=True,
        verbose_name="创建时间"
    )

    class Meta:
        verbose_name = "反应器拟合历史记录"
        verbose_name_plural = "反应器拟合历史记录"
        ordering = ["-timestamp"]  # 按时间倒序排列

    def __str__(self):
        return f"拟合记录 [{self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}]"