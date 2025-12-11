# flow_reactor_app/templatetags/custom_filters.py
from django import template

register = template.Library()

# 定义获取字典值的过滤器（模板中用于 input_data|get_item:field）
@register.filter
def get_item(dictionary, key):
    """从字典中安全获取指定键的值"""
    if not isinstance(dictionary, dict):
        return ''
    return dictionary.get(key, '')