from django import template

register = template.Library()

@register.filter(name='get_item')
def get_item(dictionary, key):
    """获取字典中的值"""
    return dictionary.get(key)