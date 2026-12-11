"""
正则需要掌握的内容
re模块
re.compile(pattern)---编译 返回pattern object
建议：使用正则前先编译，通过编译后的pattern object调用正则相关的方法，可以省去每次pattern的传递方式
正则相关方法
.search()全文搜索，只返回第一个匹配
.match()
.sub()
.findall()全文搜索，返回所有匹配的内容，list[str]
.finditer()全文搜索，返回所有匹配的内容，list[match obj]
"""
import re
md_conten="这里有一张图![示意图](images/demo(1).png)再来一张![图片](images/demo(1).png)"
image_name="demo(1).png"
rep=re.compile(r"\![.*?\]\(.*?"+re.escape(image_name)+".*?\)]")
#编译正则(不变)正则中有俩类字符元字符.*?![a-z]{}字面字符a png
#1.search:全文找[第一个]匹配->返回match对象
match_obj=rep.search(md_conten)
print("1.search结果:",match_obj.group() if match_obj else "未找到")
print(match_obj)
