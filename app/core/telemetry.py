from __future__ import annotations

from dataclasses import dataclass

# ราคาอ้างอิงต่อ 1,000,000 tokens (USD): (input_price, output_price)
# อัปเดตตัวเลขนี้ได้ตลอดตามตารางราคาล่าสุดของ Gemini API
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.10, 0.40),
}

@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, prompt_tokens: int | None, completion_tokens: int | None) -> None:
        self.input_tokens += int(prompt_tokens or 0)
        self.output_tokens += int(completion_tokens or 0)

    def estimate_cost_usd(self, model_name: str) -> float:
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_name, (0.0, 0.0))
        cost = (
            self.input_tokens * in_rate + self.output_tokens * out_rate
        ) / 1_000_000
        return round(cost, 6)