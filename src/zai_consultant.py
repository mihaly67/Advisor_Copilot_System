#!/usr/bin/env python3
"""
Z.ai Élő Konzulens Kliens (GLM-4-Plus)
=====================================
Közvetlen API kapcsolat a Z.ai (https://api.z.ai/api/paas/v4) szerverével.
"""

import sys
import json
import requests

API_KEY = "7395345431a8477dab494f579273ada5.DypCzQ9rdPaWuubT"
URL = "https://api.z.ai/api/paas/v4/chat/completions"
MODEL = "glm-4-plus"


def ask_zai(prompt: str, max_tokens: int = 1500) -> str:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Te vagy Z.ai, Jules kvantitatív kereskedési rendszereinek és a Scalper Copilotnak "
                    "a vezető AI kutatója. Válaszolj szakmailag, mélyrehatóan, pontos matematikai és "
                    "architektúrális javaslatokkal magyar nyelven."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens
    }

    try:
        response = requests.post(URL, headers=headers, json=payload, timeout=60)
        if response.status_code != 200:
            return f"Z.ai API Hiba ({response.status_code}): {response.text}"

        data = response.json()
        return data["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Hálózati hiba a Z.ai hívásakor: {e}"


if __name__ == "__main__":
    test_prompt = (
        "Szia Z.ai! Jules XAUUSD M1 Scalper rendszerén dolgozunk.\n"
        "A fő technikai probléma: a modell sokszor elcsúszik az irányban (pl. erős long trendben is short biast vesz fel, "
        "vagy lokális kanócok miatt flipel az iránya). A cél a feature-ök leszűkítése 8-10 tiszta deriváltra "
        "(a SHAP elemzés alapján: ema_cross, ema_s_60, ema_s_30, ema_d_5, ret_5, dir_x_mom, mom_persistence, rv_60, micro_trend, atr_pct).\n\n"
        "A kérdésünk hozzád:\n"
        "1. Milyen modellt / architektúrát javasolsz a fenti problémára (pl. Microsoft Qlib DoubleEnsemble, TRA - Temporal Routing Adaptor, TabNet, vagy egy LightGBM + Neurális Stacking kapuzás)?\n"
        "2. Hogyan oldjuk meg matematikai és feature szinten, hogy a modell szigorúan kövesse a makro/mikro trendet és soha ne forduljon szembe az egyértelmű iránnyal?\n"
        "3. Milyen címkézést és veszteségfüggvényt (loss) javasolsz az M1 arany scalpoláshoz?"
    )

    print("[*] Z.ai (GLM-4-Plus) megkérdezése folyamatban...")
    valasz = ask_zai(test_prompt)
    print("\n" + "="*60)
    print("Z.AI VÁLASZA:")
    print("="*60)
    print(valasz)
    print("="*60)

