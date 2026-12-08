"""
Copiloto Operativo COER Áncash / SERNANP (KallpaCOER 3D).

Inspirado en la arquitectura de Function Calling determinista de HeredIAns (RutaSegura)
y la georreferenciación de respuesta de AMPARA 2.0:
  - Consulta exclusivamente las salidas del modelo neuronal a 3 km y su auditoría contrafactual.
  - Si `GEMINI_API_KEY` está configurada en variables de entorno, enriquece la redacción
    usando Gemini REST API con contexto estrictamente grounded.
  - Si no hay API key (ej. evaluación reproducible local por el jurado), responde de forma
    100% determinista, rápida y sin errores usando las mismas herramientas operativas.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import requests


def _format_top_zones(zones: list[dict[str, Any]], key: str, limit: int = 4) -> list[dict[str, Any]]:
    return sorted(zones, key=lambda z: z[key], reverse=True)[:limit]


def build_coer_bulletin(payload: dict[str, Any]) -> str:
    """Genera un Boletín Operativo Dual listo para despacho COER Áncash / SERNANP."""
    times = payload["times"]
    audit = payload["counterfactual"]
    zones = payload["zones"]
    model = payload["model"]

    top_fire = _format_top_zones(zones, "fire_peak", 4)
    top_frost = _format_top_zones(zones, "frost_peak", 4)
    false_alarm_zones = sorted(zones, key=lambda z: z["gfs_false_frost_hrs"], reverse=True)[:3]

    lines = [
        "======================================================================",
        "  BOLETÍN OPERATIVO DE ALERTA DUAL · KALLPACOER 3D (COER / SERNANP)  ",
        "======================================================================",
        f"Periodo evaluado (Hora Perú): {times[0]['lima_label']} -> {times[-1]['lima_label']}",
        f"Fuente climática            : {payload.get('gfs_source', 'Open-Meteo GFS')}",
        f"Modelo de downscaling (3 km): {model.get('architecture')} ({model.get('source')})",
        f"Emitido                     : {datetime.now().strftime('%Y-%m-%d %H:%M')} (local)",
        "",
        "1. PRIORIDAD VESPERTINA · PELIGRO DE INCENDIO FORESTAL ANDINO (IFIA 3 km)",
        "----------------------------------------------------------------------",
    ]
    for idx, z in enumerate(top_fire, 1):
        lines.append(
            f"  [{idx}] {z['name']} ({z['dem_m']:.0f} m · {z['province']}) -> "
            f"IFIA {z['fire_peak']:.1f}/100 ({z['fire_peak_level']}) a las {z['fire_peak_lima']}"
        )
        lines.append(
            f"      Viento máx 3 km: {z['wind_max_3km_ms']:.1f} m/s ({z['wind_max_3km_ms']*3.6:.0f} km/h) "
            f"hacia {z['fire_spread_dir']} | RH mín: {z['rh_min_3km']:.0f}% | GFS 27 km estimaba IFIA {z['fire_peak_gfs']:.1f}"
        )
        lines.append(
            f"      Base de respuesta: {z['nearest_base']['name']} ({z['nearest_base']['distance_km']} km)"
        )

    lines += [
        "",
        "2. PRIORIDAD MADRUGADA · ALERTA FOCALIZADA DE HELADAS (IHA 3 km)",
        "----------------------------------------------------------------------",
    ]
    for idx, z in enumerate(top_frost, 1):
        lines.append(
            f"  [{idx}] {z['name']} ({z['dem_m']:.0f} m) -> "
            f"IHA {z['frost_peak']:.1f}/100 ({z['frost_peak_level']}) · {z['frost_type']} · {z['frost_peak_lima']}"
        )
        lines.append(
            f"      T mín 3 km: {z['t_min_3km']:.1f} °C (Wind Chill {z['wc_min_3km']:.1f} °C) "
            f"| GFS 27 km decía {z['t_min_gfs']:.1f} °C"
        )

    lines += [
        "",
        "3. AUDITORÍA CONTRAFACTUAL · VALOR OPERATIVO DEL MODELO 3 km vs GFS 27 km",
        "----------------------------------------------------------------------",
        f"  • Vientos fuertes (>=8 m/s) omitidos por GFS 27 km : {audit['wind8_omission_pct_gfs']}% "
        f"({audit['wind8_px_hours_3km']} vs {audit['wind8_px_hours_gfs']} px-h)",
        f"  • Focos de incendio omitidos por GFS 27 km         : {audit['fire_omission_pct_gfs']}% "
        f"({audit['fire_px_hours_3km']} vs {audit['fire_px_hours_gfs']} px-h)",
        f"  • Falsas alarmas de helada eliminadas en valles    : {audit['frost_false_alarms_eliminated']} px-h",
        f"  • Discrepancia térmica máxima 3 km vs 27 km        : ±{audit['max_abs_delta_t_c']} °C",
    ]
    fa_list = [f"{z['name']} ({z['gfs_false_frost_hrs']} h)" for z in false_alarm_zones if z["gfs_false_frost_hrs"] > 0]
    if fa_list:
        lines.append(f"  • Municipios protegidos contra falsa alarma GFS    : {', '.join(fa_list)}")

    lines += [
        "",
        "4. PROTOCOLO DE DESPACHO RECOMENDADO",
        "----------------------------------------------------------------------",
        "  • 00:00–07:00 (Hora Perú): Activar alertas de helada exclusivamente en distritos",
        "    y quebradas con T <= 0.5 °C en el modelo 3 km; evitar movilización innecesaria en valles.",
        "  • 11:00–17:00 (Hora Perú): Prohibición preventiva de quemas agrícolas y patrullaje",
        "    SERNANP/COER en sectores con IFIA >= 55 siguiendo el corredor de propagación (U, V).",
        "  • Nota técnica: La hora 00:00 UTC (19:00 Perú) corresponde al ciclo de reinicialización",
        "    diaria del WRF de entrenamiento y debe interpretarse en conjunto con las horas adyacentes.",
        "======================================================================",
    ]
    return "\n".join(lines)


def _deterministic_answer(question: str, payload: dict[str, Any], selected_zone_id: str | None) -> dict[str, Any]:
    """Motor de respuesta determinista grounded sobre herramientas de `physics_engine`."""
    q = question.lower().strip()
    zones = payload["zones"]
    audit = payload["counterfactual"]

    # Detecta si el usuario preguntó por una zona específica
    matched_zone = None
    for z in zones:
        tokens = [z["name"].lower(), z["id"].lower(), z["province"].lower()]
        if any(tok in q for tok in tokens if len(tok) >= 4):
            matched_zone = z
            break
    if matched_zone is None and selected_zone_id:
        matched_zone = next((z for z in zones if z["id"] == selected_zone_id), None)

    tools_used = []

    if any(k in q for k in ("bolet", "informe", "reporte", "despacho")):
        tools_used = ["get_priority_alerts", "audit_gfs_blindspots", "generate_coer_bulletin"]
        top_f = _format_top_zones(zones, "fire_peak", 2)
        top_h = _format_top_zones(zones, "frost_peak", 2)
        answer = (
            f"Boletín operativo preparado para el horizonte {payload['times'][0]['lima_label']} – "
            f"{payload['times'][-1]['lima_label']}.\n\n"
            f"• Prioridad incendios (tarde): {top_f[0]['name']} (IFIA {top_f[0]['fire_peak']}/100, "
            f"viento hacia {top_f[0]['fire_spread_dir']} a {top_f[0]['wind_max_3km_ms']*3.6:.0f} km/h) "
            f"y {top_f[1]['name']} (IFIA {top_f[1]['fire_peak']}/100).\n"
            f"• Prioridad heladas (madrugada): {top_h[0]['name']} ({top_h[0]['t_min_3km']} °C, {top_h[0]['frost_type']}) "
            f"y {top_h[1]['name']} ({top_h[1]['t_min_3km']} °C).\n"
            f"• Auditoría GFS 27 km: nuestro modelo a 3 km corrige {audit['frost_false_alarms_eliminated']} px-h de falsas "
            f"alarmas de helada y detecta {audit['wind8_omission_pct_gfs']}% de vientos fuertes que GFS omite.\n\n"
            f"Usa el botón «Descargar boletín COER» para obtener el parte oficial completo."
        )
        return {"answer": answer, "tools_used": tools_used, "engine": "determinista-local"}

    if any(k in q for k in ("gfs", "27", "falsa", "compara", "diferencia", "error")):
        tools_used = ["audit_gfs_blindspots", "compare_zones_3km_vs_27km"]
        fa_top = sorted(zones, key=lambda z: z["gfs_false_frost_hrs"], reverse=True)[0]
        fire_top = sorted(zones, key=lambda z: z["fire_peak"] - z["fire_peak_gfs"], reverse=True)[0]
        answer = (
            f"Auditoría contrafactual Modelo IAlaMichi 3 km vs. GFS global 27 km:\n\n"
            f"1. Vientos fuertes (>= 8 m/s): GFS omite el {audit['wind8_omission_pct_gfs']}% de los eventos "
            f"(máximo 3 km: {audit['max_wind_3km_ms']} m/s vs. GFS: {audit['max_wind_gfs_ms']} m/s).\n"
            f"2. Incendios forestales: GFS omite el {audit['fire_omission_pct_gfs']}% de las celdas críticas. "
            f"Mayor brecha en {fire_top['name']} (3 km IFIA {fire_top['fire_peak']} vs. GFS {fire_top['fire_peak_gfs']}).\n"
            f"3. Falsas alarmas de helada eliminadas: {audit['frost_false_alarms_eliminated']} px-h en valles poblados. "
            f"Caso más notorio: {fa_top['name']} ({fa_top['gfs_false_frost_hrs']} h falsas en GFS; T mín real 3 km: {fa_top['t_min_3km']} °C vs. GFS: {fa_top['t_min_gfs']} °C)."
        )
        return {"answer": answer, "tools_used": tools_used, "engine": "determinista-local"}

    if any(k in q for k in ("incendio", "fuego", "brigada", "sernanp", "quema", "viento")):
        tools_used = ["rank_fire_risk_3km", "nearest_response_bases"]
        top_f = _format_top_zones(zones, "fire_peak", 3)
        rows = "\n".join(
            f"{i}. {z['name']} ({z['dem_m']:.0f} m): IFIA {z['fire_peak']}/100 ({z['fire_peak_level']}) "
            f"a las {z['fire_peak_lima']} · viento {z['wind_max_3km_ms']:.1f} m/s hacia {z['fire_spread_dir']}, "
            f"RH mín {z['rh_min_3km']}% · base más cercana: {z['nearest_base']['name']} ({z['nearest_base']['distance_km']} km)."
            for i, z in enumerate(top_f, 1)
        )
        answer = f"Despacho prioritario contra incendios forestales (modelo 3 km):\n\n{rows}"
        return {"answer": answer, "tools_used": tools_used, "engine": "determinista-local"}

    if any(k in q for k in ("helada", "frio", "frío", "madrugada", "cultivo", "ganad")):
        tools_used = ["rank_frost_risk_3km", "classify_black_vs_white_frost"]
        top_h = _format_top_zones(zones, "frost_peak", 3)
        rows = "\n".join(
            f"{i}. {z['name']} ({z['dem_m']:.0f} m): IHA {z['frost_peak']}/100 ({z['frost_peak_level']}) "
            f"· T mín {z['t_min_3km']} °C (Wind Chill {z['wc_min_3km']} °C) · {z['frost_type']} a las {z['frost_peak_lima']}."
            for i, z in enumerate(top_h, 1)
        )
        answer = (
            f"Alerta focalizada de heladas nocturnas (excluyendo {audit['frost_false_alarms_eliminated']} px-h "
            f"de falsas alarmas del GFS 27 km):\n\n{rows}"
        )
        return {"answer": answer, "tools_used": tools_used, "engine": "determinista-local"}

    if matched_zone is not None:
        tools_used = ["inspect_zone_3km", "nearest_response_base"]
        z = matched_zone
        answer = (
            f"Diagnóstico 3 km para {z['name']} ({z['province']} · {z['dem_m']:.0f} m · {z['sector_type']}):\n\n"
            f"• Incendio (IFIA máx): {z['fire_peak']}/100 ({z['fire_peak_level']}) a las {z['fire_peak_lima']} "
            f"— propagación hacia {z['fire_spread_dir']} ({z['wind_max_3km_ms']*3.6:.0f} km/h, RH mín {z['rh_min_3km']}%). "
            f"GFS 27 km solo estimaba IFIA {z['fire_peak_gfs']}.\n"
            f"• Helada (IHA máx): {z['frost_peak']}/100 ({z['frost_peak_level']}) a las {z['frost_peak_lima']} "
            f"— T mín 3 km: {z['t_min_3km']} °C vs. GFS: {z['t_min_gfs']} °C ({z['frost_type']}).\n"
            f"• Base de respuesta: {z['nearest_base']['name']} a {z['nearest_base']['distance_km']} km.\n"
            f"• Acción recomendada: {z['recommended_action']}"
        )
        return {"answer": answer, "tools_used": tools_used, "engine": "determinista-local"}

    # Resumen ejecutivo general
    tools_used = ["get_priority_alerts", "audit_gfs_blindspots"]
    z0 = zones[0]
    answer = (
        f"Resumen operativo actual (modelo 3 km · {payload['times'][0]['lima_label']} a {payload['times'][-1]['lima_label']}):\n\n"
        f"• Zona de máxima prioridad: {z0['name']} (score {z0['priority_score']}/100 · peligro dominante: {z0['dominant_hazard']}).\n"
        f"• Acción inmediata: {z0['recommended_action']}\n"
        f"• Brecha frente a GFS 27 km: {audit['wind8_omission_pct_gfs']}% de vientos fuertes omitidos por GFS y "
        f"{audit['frost_false_alarms_eliminated']} px-h de falsas alarmas de helada depuradas.\n\n"
        f"Puedes preguntarme por cualquier distrito/quebrada (ej. Huaraz, Llanganuco, Quilcayhuanca, Chacas), "
        f"por brigadas contra incendios, por heladas nocturnas o por la comparativa contra GFS."
    )
    return {"answer": answer, "tools_used": tools_used, "engine": "determinista-local"}


def answer_copilot(question: str, payload: dict[str, Any], selected_zone_id: str | None = None) -> dict[str, Any]:
    """
    Ejecuta las herramientas deterministas y, si existe GEMINI_API_KEY en el entorno,
    refina la respuesta operativa con Gemini sin alucinar cifras fuera del modelo 3 km.
    """
    base = _deterministic_answer(question, payload, selected_zone_id)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return base

    # Contexto compacto grounded con las cifras exactas del modelo 3 km
    top5 = payload["zones"][:5]
    summary_ctx = "\n".join(
        f"- {z['name']} ({z['dem_m']:.0f}m): IFIA={z['fire_peak']} ({z['fire_peak_lima']}, dir={z['fire_spread_dir']}, W={z['wind_max_3km_ms']}m/s, RHmin={z['rh_min_3km']}%), "
        f"IHA={z['frost_peak']} (Tmin3km={z['t_min_3km']}C vs GFS={z['t_min_gfs']}C, falsasGFS={z['gfs_false_frost_hrs']}h), Base={z['nearest_base']['name']} ({z['nearest_base']['distance_km']}km)"
        for z in top5
    )
    prompt = (
        "Eres KallpaCOER, copiloto técnico del COER Áncash y SERNANP (Parque Nacional Huascarán). "
        "Responde en español, conciso (máx 140 palabras), en tono operativo institucional, usando SOLO "
        "los datos verificados de nuestro modelo de downscaling a 3 km.\n\n"
        f"Pregunta del operador: {question}\n\n"
        f"Respuesta base de herramientas deterministas:\n{base['answer']}\n\n"
        f"Top 5 zonas priorizadas:\n{summary_ctx}\n"
    )
    try:
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}",
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=15,
        )
        if r.status_code == 200:
            data = r.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            if text:
                return {
                    "answer": text,
                    "tools_used": base["tools_used"],
                    "engine": "gemini-2.5-flash (grounded 3 km)",
                }
    except Exception:
        pass
    return base


def build_bilingual_alert(zone: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """
    Genera una alerta comunitaria bilingüe (Español + Quechua Ancashino)
    lista para radio rural, megafonía municipal o WhatsApp, basada 100%
    en los valores del modelo neuronal a 3 km.
    """
    name = zone["name"].replace("PNH · ", "")
    elev = int(round(zone["dem_m"]))
    fire = float(zone["fire_peak"])
    frost = float(zone["frost_peak"])
    wind_kmh = int(round(float(zone["wind_max_3km_ms"]) * 3.6))
    rh = int(round(float(zone["rh_min_3km"])))
    t_min = float(zone["t_min_3km"])
    dir_txt = zone["fire_spread_dir"]
    base_name = zone["nearest_base"]["name"]
    base_km = zone["nearest_base"]["distance_km"]
    fire_hora = zone["fire_peak_lima"]
    frost_hora = zone["frost_peak_lima"]

    if fire >= frost and fire >= 45.0:
        hazard_es = "ALERTA DE INCENDIO FORESTAL"
        hazard_qu = "NINA RUPAY WILLAKUY"
        level_qu = "ANATSAQ (CRÍTICO)" if fire >= 70 else "HATUN (ALTO)"
        es_msg = (
            f"ALERTA COER 3 KM · {name} ({elev} m). "
            f"Peligro {zone['fire_peak_level']} de incendio (IFIA {fire:.0f}/100) a las {fire_hora}. "
            f"Viento de {wind_kmh} km/h hacia {dir_txt} y humedad {rh}%. "
            f"No realice quemas agrícolas. Base activa: {base_name} ({base_km} km)."
        )
        qu_msg = (
            f"WILLAKUY COER 3 KM · {name} markachaw ({elev} m). "
            f"{fire_hora} pachachaw nina rupay {level_qu} kanqa (IFIA {fire:.0f}/100). "
            f"Sinchi wayra {wind_kmh} km/h {dir_txt} lawman aywan, chakishqa pacha ({rh}% RH). "
            f"Ama chakrata rupachiychu; mallkikunata qiwñakunata kuydashun. "
            f"Yanapaq wasi: {base_name} ({base_km} km)."
        )
        voice_es = (
            f"Atención {name}. Alerta {zone['fire_peak_level']} de incendio forestal a las {fire_hora}. "
            f"Viento de {wind_kmh} kilómetros por hora hacia {dir_txt}. No realice quemas agrícolas."
        )
    elif frost >= 45.0:
        hazard_es = "ALERTA DE HELADA NOCTURNA"
        hazard_qu = "QASA CHIRI WILLAKUY"
        level_qu = "SINCHI QASA" if frost >= 70 else "HATUN QASA"
        es_msg = (
            f"ALERTA COER 3 KM · {name} ({elev} m). "
            f"{zone['frost_type']} prevista a las {frost_hora}: T mín {t_min:.1f} °C "
            f"(Wind Chill {zone['wc_min_3km']:.1f} °C). "
            f"Proteja cultivos, ganado y familias vulnerables."
        )
        qu_msg = (
            f"WILLAKUY COER 3 KM · {name} markachaw ({elev} m). "
            f"{frost_hora} qoya pachachaw {level_qu} shamunqa: chiri {t_min:.1f} °C. "
            f"Chakrakunata qatay, uywakunata qinchaman yaykatsiy, wawakunata awilukunata allilla qatay. "
            f"Yanapaq wasi: {base_name} ({base_km} km)."
        )
        voice_es = (
            f"Atención {name}. Alerta de {zone['frost_type']} a las {frost_hora} con temperatura mínima "
            f"de {t_min:.1f} grados bajo control del modelo tres kilómetros. Proteja cultivos y ganado."
        )
    else:
        hazard_es = "VIGILANCIA PREVENTIVA 3 KM"
        hazard_qu = "ALLI YARPAY WILLAKUY"
        es_msg = (
            f"REPORTE COER 3 KM · {name} ({elev} m). "
            f"Condición estable: T mín {t_min:.1f} °C, viento máx {wind_kmh} km/h, RH mín {rh}%. "
            f"Sin alerta crítica; se descartan {zone['gfs_false_frost_hrs']} h de falsa alarma GFS 27 km."
        )
        qu_msg = (
            f"WILLAKUY COER 3 KM · {name} markachaw ({elev} m). "
            f"Kanan pacha allillam: chiri {t_min:.1f} °C, wayra {wind_kmh} km/h. "
            f"Manam hatun qasa ni nina kantsu; alli yarpayllawan llamkashun."
        )
        voice_es = (
            f"Reporte para {name}. Condición estable a tres kilómetros. Temperatura mínima "
            f"{t_min:.1f} grados y viento máximo {wind_kmh} kilómetros por hora."
        )

    return {
        "zone_id": zone["id"],
        "zone_name": zone["name"],
        "hazard_es": hazard_es,
        "hazard_qu": hazard_qu,
        "spanish": es_msg,
        "quechua_ancash": qu_msg,
        "voice_script": voice_es,
        "whatsapp_text": f"*{hazard_es} / {hazard_qu}*\n\n[ES] {es_msg}\n\n[QU-ANC] {qu_msg}",
        "model_source": payload["model"].get("architecture", "AndesResUNetFiLM"),
    }
