+++
title = "显卡故障排查--掉驱动篇"
source_url = "https://mp.weixin.qq.com/s?__biz=MzkxMjI0OTMxMQ==&mid=2247486804&idx=2&sn=4f5e54ac2b7d885da4c3893e6402305e&chksm=c10e95e4f6791cf25e5e8b3ee4aac4b5b1fc698b4cfc6ae01945e4f59a2863f4b147d7571d81#rd"
section = "ServiceSupport"
page_type = "technical_support_article"
applies_to = "graphics_cards"
collected_at = "2026-08-15"
verified_at = "2026-11-20"
language = "zh-CN"
related_urls = ["https://mp.weixin.qq.com/mp/appmsgalbum?__biz=MzkxMjI0OTMxMQ%3D%3D&action=getalbum&album_id=3080859732426358792"]
asset_urls = ["http://mmecoa.qpic.cn/mmecoa_jpg/nEOLvuC8HqzmxVsvkp03L99wH2Hkc2W2ibeHQqfuBpyKJU8qMr2S4ujy93M0EOE2tOFibXibX3EIORwzscxI4LnQA/300", "https://mmecoa.qpic.cn/mmecoa_jpg/nEOLvuC8HqzmxVsvkp03L99wH2Hkc2W2zPEUfeQPMsA1nuhJGJyGjZL8HC33cQhj6elGvbZMbmKu0WSFib4yDuQ/640"]
transcription_status = "verified"
last_checked_at = "2026-11-20"
source_status = "body_verified"
image_transcription_status = "verified"
coverage_notes = ["逐段核对瀚铠微信文章的唯一正文长图，未见正文视频。本文整理其中的通用掉驱动排查要点。","原文面向 Windows 与 AMD 显卡，未给出某个显卡型号的专用驱动版本或温度阈值。"]
+++

# 显卡故障排查--掉驱动篇

## 先怎么处理

先恢复显卡默认频率和电压，取消内存超频，关闭游戏叠加层和录屏软件后复测。若问题在更换驱动后才出现，可回滚到此前稳定的版本。需要重装时，优先使用 AMD 官网与显卡型号匹配的 WHQL 驱动，而不是测试版。

## 逐项排查

1. **清理旧驱动**：原文建议在 Windows 安全模式中用 DDU 清除旧 AMD 驱动，重启后再安装稳定版。是否能恢复出厂安装设置取决于当前安装程序。
2. **排除软件和设置冲突**：逐项停用超频或监控工具，复测 FreeSync、Radeon Anti-Lag 等功能关闭后是否仍会崩溃。软件冲突测试不等于建议长期关闭系统更新或安全防护。
3. **检查供电、散热与接触**：用 GPU-Z 等工具观察温度，检查机箱风道、风扇灰尘及电源功率。高功耗显卡按供电要求使用独立线缆，不用同一根线分接多个接口。关机断电后检查显卡、内存与供电线是否插牢，必要时请专业人员换 PCIe 插槽或供电线复测。
4. **进一步定位**：按主板厂商说明核对 BIOS/UEFI 和 PCIe 兼容设置，不盲目强制某一代速率。原图列举 FurMark 和 3DMark Time Spy，可由熟悉硬件的人比较持续负载与日常游戏中的表现。还可在另一台电脑交叉测试显卡，或用 MemTest86 检查内存。仅特定应用或游戏发作不等于显卡损坏，重装系统是最后手段。

## 来源

- 发布账号：瀚铠微信公众号
- 发布日期：2025-03-26
- 原始文章：[微信文章](https://mp.weixin.qq.com/s?__biz=MzkxMjI0OTMxMQ==&mid=2247486804&idx=2&sn=4f5e54ac2b7d885da4c3893e6402305e&chksm=c10e95e4f6791cf25e5e8b3ee4aac4b5b1fc698b4cfc6ae01945e4f59a2863f4b147d7571d81#rd)
- 所属专辑：[技术支持](index.md)，专辑序号 9
- 正文依据：[原文图片](https://mmecoa.qpic.cn/mmecoa_jpg/nEOLvuC8HqzmxVsvkp03L99wH2Hkc2W2zPEUfeQPMsA1nuhJGJyGjZL8HC33cQhj6elGvbZMbmKu0WSFib4yDuQ/640)，于 2026-11-20 核对
