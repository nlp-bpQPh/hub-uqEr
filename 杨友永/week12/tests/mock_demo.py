import json, sys, time
sys.path.insert(0, ".")
import config
from agents.supervisor import Supervisor, default_plan


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def json_call(self, system, user, max_tokens=2000):
        self.calls += 1
        if "请把任务拆成" in user:
            return default_plan(config.DEFAULT_DATE)
        if "地面交通规划子 Agent" in user:
            if "森兰花园城" in user:
                return [
                    {"mode": "地铁", "duration_min": 85, "cost_cny": "7元",
                     "risk": "换乘2次、早高峰拥挤、行李多不便",
                     "description": "6号线洲海路站→世纪大道换2号线→浦东机场", "confidence": "中"},
                    {"mode": "地铁+磁浮", "duration_min": 70, "cost_cny": "57元",
                     "risk": "磁浮有班次间隔，早班 07:00 才开", "description": "2号线→龙阳路→磁浮→机场", "confidence": "中"},
                    {"mode": "打车/网约车", "duration_min": 55, "cost_cny": "120~160元",
                     "risk": "早高峰拥堵、约车等待", "description": "约43.5km 直达", "confidence": "中"},
                    {"mode": "自驾", "duration_min": 45, "cost_cny": "60~100元（含停车）",
                     "risk": "机场停车贵、找车位", "description": "约43.5km 自驾", "confidence": "中"},
                ]
            return [
                {"mode": "打车/网约车", "duration_min": 25, "cost_cny": "45~60元",
                 "risk": "排队等车、旺季等候", "description": "约20.3km 直达", "confidence": "中"},
                {"mode": "公交", "duration_min": 55, "cost_cny": "3~5元",
                 "risk": "班次间隔、停站多、拖行李不便", "description": "凤凰机场→市区公交", "confidence": "低"},
                {"mode": "租车自驾", "duration_min": 25, "cost_cny": "150~300元/天",
                 "risk": "需驾照、取还车耗时", "description": "机场取车自驾 20km", "confidence": "中"},
            ]
        return None

    def complete(self, system, user, max_tokens=1200):
        self.calls += 1
        if "产出最终的出行行程方案" in user:
            return ("## 一、行程总览\n"
                    "12 月 31 日：上海森兰花园城 → 浦东机场 → 三亚凤凰机场 → 鹿回头风景区。\n\n"
                    "## 二、时间线\n"
                    "| 时间 | 事项 | 说明 |\n|---|---|---|\n"
                    "| 05:30 | 起床 | 行李前一晚打包 |\n"
                    "| 06:00 | 出门 | 地铁 6 号线洲海路站（首班约 05:41） |\n"
                    "| 06:00-07:25 | 地铁到浦东机场 | 约 85 分钟，7 元 |\n"
                    "| 07:25-08:20 | 值机/安检/登机 | 提前 2 小时到机场 |\n"
                    "| 08:20-11:45 | 航班 MU426 | 浦东 T1 → 凤凰 T1 |\n"
                    "| 11:45-12:30 | 取行李 | 约 30-45 分钟 |\n"
                    "| 12:30-12:55 | 打车 | 约 20.3km，25 分钟，45~60 元 |\n"
                    "| 12:55 | 到达鹿回头风景区 | |\n\n"
                    "## 三、地面交通方案对比\n见子 Agent 数据。\n\n"
                    "## 四、航班候选\nMU426 08:20→11:45 等。\n\n"
                    "## 五、天气与穿着\n上海 2.1~8.7°C 毛毛雨（86%）；三亚 20.2~27.6°C 阴。\n\n"
                    "## 六、风险与备选\n早高峰；改坐 MU5373。\n\n"
                    "## 七、出发前 checklist\n证件、雨伞、外套。\n")
        return ""

    def stats(self):
        return {"calls": self.calls, "prompt_tokens": 0, "completion_tokens": 0}


if __name__ == "__main__":
    fake = FakeLLM()
    sup = Supervisor(llm=fake, verbose=True)
    t0 = time.time()
    out = sup.run(config.DEFAULT_TASK)
    print("ELAPSED", round(time.time() - t0, 1), "s")
    print("subtasks:", [(s["id"], s["agent"], s["ok"], round(s["elapsed_s"], 1)) for s in out["subtasks"]])
    print("final len:", len(out["final"]))
    from pathlib import Path
    Path("/tmp/w15_fake_out.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved /tmp/w15_fake_out.json")
