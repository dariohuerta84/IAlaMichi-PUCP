"""
Catálogo georreferenciado de distritos, sectores del Parque Nacional Huascarán (SERNANP)
y bases operativas del COER Áncash / Bomberos / Salud dentro de la grilla oficial WRF 3 km (70x35).

Todas las coordenadas fueron validadas dentro del dominio de `data/static.npz`:
  lat: -10.2642 a -8.4031  |  lon: -78.0330 a -77.1036
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# 18 zonas priorizadas de monitoreo (municipios del Callejón de Huaylas, Conchucos y sectores PNH)
MONITORED_ZONES: list[dict[str, Any]] = [
    {
        "id": "huaraz",
        "name": "Huaraz",
        "province": "Huaraz",
        "sector_type": "Capital / Urbano-Periurbano",
        "lat": -9.5278,
        "lon": -77.5278,
        "ecosystem": "Valle interandino y laderas de eucalipto/matorral",
        "primary_exposure": "Incendios periurbanos por ráfagas vespertinas y sequedad",
        "population_est": 64000,
    },
    {
        "id": "independencia",
        "name": "Independencia / Monterrey",
        "province": "Huaraz",
        "sector_type": "Distrito / Corredor Periurbano",
        "lat": -9.4900,
        "lon": -77.5300,
        "ecosystem": "Quebradas secas y pastizales de ladera",
        "primary_exposure": "Propagación rápida de incendios hacia zona urbana",
        "population_est": 78000,
    },
    {
        "id": "pnh_quilcayhuanca",
        "name": "PNH · Quebrada Quilcayhuanca",
        "province": "Huaraz",
        "sector_type": "SERNANP · Área Natural Protegida",
        "lat": -9.4800,
        "lon": -77.3800,
        "ecosystem": "Bosques de queñual (Polylepis), bofedales y pajonal altoandino",
        "primary_exposure": "Riesgo dual: heladas severas nocturnas e incendios de pajonal",
        "population_est": 1200,
    },
    {
        "id": "pnh_llanganuco",
        "name": "PNH · Quebrada Llanganuco",
        "province": "Yungay",
        "sector_type": "SERNANP · Área Natural Protegida",
        "lat": -9.0650,
        "lon": -77.6450,
        "ecosystem": "Queñuales críticos, lagunas glaciares y turismo masivo",
        "primary_exposure": "Sequedad extrema (<10% RH) con vientos encajonados >13 m/s",
        "population_est": 1800,
    },
    {
        "id": "pnh_santa_cruz",
        "name": "PNH · Quebrada Santa Cruz",
        "province": "Huaylas",
        "sector_type": "SERNANP · Área Natural Protegida",
        "lat": -8.9200,
        "lon": -77.6100,
        "ecosystem": "Pajonal de puna y corredor de alta montaña",
        "primary_exposure": "Heladas recurrentes de madrugada y viento en abras",
        "population_est": 950,
    },
    {
        "id": "pnh_carpa_pastoruri",
        "name": "PNH · Sector Carpa / Pastoruri",
        "province": "Recuay",
        "sector_type": "SERNANP · Área Natural Protegida",
        "lat": -9.8900,
        "lon": -77.2600,
        "ecosystem": "Rodales de Puya Raimondii y pajonal altoandino",
        "primary_exposure": "Heladas intensas (<-3 °C) e incendios en rodales de Puya",
        "population_est": 1100,
    },
    {
        "id": "carhuaz",
        "name": "Carhuaz",
        "province": "Carhuaz",
        "sector_type": "Municipio · Callejón de Huaylas",
        "lat": -9.2819,
        "lon": -77.6447,
        "ecosystem": "Valle agrícola frutícola y laderas de la Cordillera Blanca",
        "primary_exposure": "Quemas agrícolas descontroladas bajo viento de tarde",
        "population_est": 15200,
    },
    {
        "id": "yungay",
        "name": "Yungay",
        "province": "Yungay",
        "sector_type": "Municipio · Callejón de Huaylas",
        "lat": -9.1397,
        "lon": -77.7450,
        "ecosystem": "Valle agrícola y zona de amortiguamiento del Huascarán",
        "primary_exposure": "Ráfagas >11 m/s en época seca y quema de rastrojos",
        "population_est": 20100,
    },
    {
        "id": "caraz",
        "name": "Caraz",
        "province": "Huaylas",
        "sector_type": "Municipio · Callejón de Huaylas",
        "lat": -9.0467,
        "lon": -77.8108,
        "ecosystem": "Valle cálido agrícola (papa, maíz, flores, frutales)",
        "primary_exposure": "Alta sequedad vespertina y propagación de incendios de ladera",
        "population_est": 24800,
    },
    {
        "id": "recuay",
        "name": "Recuay",
        "province": "Recuay",
        "sector_type": "Municipio · Callejón de Huaylas Sur",
        "lat": -9.7219,
        "lon": -77.4561,
        "ecosystem": "Piso quechua alto y ganadería extensiva",
        "primary_exposure": "Zona con frecuentes falsas alarmas de helada en GFS 27 km",
        "population_est": 4900,
    },
    {
        "id": "catac",
        "name": "Cátac",
        "province": "Recuay",
        "sector_type": "Municipio · Meseta Alta",
        "lat": -9.8058,
        "lon": -77.4317,
        "ecosystem": "Pajonal ganadero y cabecera del río Santa",
        "primary_exposure": "Ganadería vulnerable a enfriamiento nocturno y quemas de pastos",
        "population_est": 4200,
    },
    {
        "id": "olleros",
        "name": "Olleros",
        "province": "Huaraz",
        "sector_type": "Municipio · Amortiguamiento PNH",
        "lat": -9.6650,
        "lon": -77.4600,
        "ecosystem": "Laderas agrícolas y acceso sur al Parque Nacional Huascarán",
        "primary_exposure": "Riesgo de incendio hacia zona intangible del PNH",
        "population_est": 2600,
    },
    {
        "id": "conococha",
        "name": "Meseta de Conococha",
        "province": "Recuay",
        "sector_type": "Ecosistema Crítico · Cabecera de Cuenca",
        "lat": -10.1233,
        "lon": -77.2914,
        "ecosystem": "Laguna y humedal altoandino (>4,050 m)",
        "primary_exposure": "Heladas radiativas, Wind Chill y vientos sostenidos",
        "population_est": 1500,
    },
    {
        "id": "chavin",
        "name": "Chavín de Huántar",
        "province": "Huari",
        "sector_type": "Municipio · Callejón de Conchucos",
        "lat": -9.5936,
        "lon": -77.1772,
        "ecosystem": "Valle interandino oriental y patrimonio arqueológico",
        "primary_exposure": "Heladas nocturnas reales (GFS sobre-alerta 12×) y sequedad",
        "population_est": 8800,
    },
    {
        "id": "chacas",
        "name": "Chacas",
        "province": "Asunción",
        "sector_type": "Municipio · Callejón de Conchucos",
        "lat": -9.1603,
        "lon": -77.3647,
        "ecosystem": "Valle de Conchucos al pie del Huantsán / Contrahierbas",
        "primary_exposure": "Caso crítico de falsas alarmas en GFS (sesgo +6.9 °C)",
        "population_est": 5400,
    },
    {
        "id": "huari",
        "name": "Huari",
        "province": "Huari",
        "sector_type": "Municipio · Callejón de Conchucos",
        "lat": -9.3469,
        "lon": -77.1725,
        "ecosystem": "Agricultura de ladera y ganadería altoandina",
        "primary_exposure": "Gestión hídrica/heladas y incendios forestales en laderas secas",
        "population_est": 9700,
    },
    {
        "id": "san_luis",
        "name": "San Luis",
        "province": "Carlos F. Fitzcarrald",
        "sector_type": "Municipio · Conchucos Norte",
        "lat": -9.0886,
        "lon": -77.3264,
        "ecosystem": "Quebradas empinadas con ráfagas >10 m/s",
        "primary_exposure": "Vientos fuertes de ladera y agricultura familiar",
        "population_est": 11800,
    },
    {
        "id": "pariacoto",
        "name": "Pariacoto / Cordillera Negra",
        "province": "Huaraz",
        "sector_type": "Municipio · Vertiente Occidental",
        "lat": -9.5553,
        "lon": -77.8828,
        "ecosystem": "Vertiente occidental seca (matorral, frutales y pajonal seco)",
        "primary_exposure": "Mayor frecuencia de sequedad extrema + viento (126 h en junio)",
        "population_est": 4300,
    },
]

# Bases operativas y centros de respuesta territorial (herencia arquitectónica de AMPARA 2.0)
RESPONSE_BASES: list[dict[str, Any]] = [
    {
        "id": "coer_huaraz",
        "name": "COER Áncash · Sede Central Huaraz",
        "kind": "COER / Puesto de Comando",
        "lat": -9.5260,
        "lon": -77.5285,
        "resources": "Brigada forestal regional, monitoreo 24/7, almacén INDECI",
    },
    {
        "id": "sernanp_huaraz",
        "name": "SERNANP · Jefatura P.N. Huascarán",
        "kind": "Guardaparques / Brigada Forestal",
        "lat": -9.5210,
        "lon": -77.5240,
        "resources": "Guardaparques especializados en combate de incendios de altura",
    },
    {
        "id": "bomberos_huaraz",
        "name": "Cía. Bomberos Santiago Antúnez de Mayolo N° 84",
        "kind": "Bomberos",
        "lat": -9.5295,
        "lon": -77.5292,
        "resources": "Unidades autobomba y rescate urbano-forestal",
    },
    {
        "id": "puesto_llanganuco",
        "name": "Puesto de Control SERNANP · Llanganuco",
        "kind": "Puesto Guardaparques",
        "lat": -9.0750,
        "lon": -77.6550,
        "resources": "Primera respuesta en quebradas Llanganuco y Huascarán Norte",
    },
    {
        "id": "base_caraz",
        "name": "Cía. Bomberos Caraz N° 181 / Hospital San Juan de Dios",
        "kind": "Bomberos / Salud",
        "lat": -9.0480,
        "lon": -77.8090,
        "resources": "Despacho rápido sector norte (Caraz, Santa Cruz, Parón)",
    },
    {
        "id": "base_carhuaz",
        "name": "Base Defensa Civil & Hospital de Apoyo Carhuaz",
        "kind": "Defensa Civil / Salud",
        "lat": -9.2800,
        "lon": -77.6430,
        "resources": "Cobertura Callejón central y corredor Punta Olímpica",
    },
    {
        "id": "base_catac",
        "name": "Puesto de Respuesta Cátac / PNH Carpa",
        "kind": "Defensa Civil / SERNANP",
        "lat": -9.8070,
        "lon": -77.4300,
        "resources": "Atención heladas meseta sur, Conococha y Pastoruri",
    },
    {
        "id": "base_huari",
        "name": "COE Provincial Huari & Hospital de Apoyo Huari",
        "kind": "COE Provincial / Salud",
        "lat": -9.3480,
        "lon": -77.1740,
        "resources": "Despacho Callejón de Conchucos (Huari, Chavín, San Marcos)",
    },
    {
        "id": "base_chacas",
        "name": "Hospital Mama Ashu & Defensa Civil Chacas",
        "kind": "Salud / Defensa Civil",
        "lat": -9.1610,
        "lon": -77.3655,
        "resources": "Soporte Conchucos centro (Asunción y San Luis)",
    },
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distancia geodésica en kilómetros."""
    r_earth = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r_earth * math.asin(math.sqrt(min(1.0, a)))


def bind_zones_to_grid(static: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Mapea cada zona monitoreada a su celda (row, col) exacta de 3 km y elevación DEM."""
    wlat = static["wrf_lats"]
    wlon = static["wrf_lons"]
    dem = static["dem"]
    bound: list[dict[str, Any]] = []
    for z in MONITORED_ZONES:
        r = int(np.argmin(np.abs(wlat - z["lat"])))
        c = int(np.argmin(np.abs(wlon - z["lon"])))
        # Encuentra la base operativa más cercana
        nearest = min(
            RESPONSE_BASES,
            key=lambda b: haversine_km(z["lat"], z["lon"], b["lat"], b["lon"]),
        )
        dist_km = round(haversine_km(z["lat"], z["lon"], nearest["lat"], nearest["lon"]), 1)
        bound.append(
            {
                **z,
                "row": r,
                "col": c,
                "grid_lat": float(wlat[r]),
                "grid_lon": float(wlon[c]),
                "dem_m": float(dem[r, c]),
                "nearest_base": {
                    "id": nearest["id"],
                    "name": nearest["name"],
                    "kind": nearest["kind"],
                    "distance_km": dist_km,
                    "resources": nearest["resources"],
                },
            }
        )
    return bound


def bind_bases_to_grid(static: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Mapea las bases operativas COER/SERNANP a la grilla 3 km para visualización 3D."""
    wlat = static["wrf_lats"]
    wlon = static["wrf_lons"]
    dem = static["dem"]
    out = []
    for b in RESPONSE_BASES:
        r = int(np.argmin(np.abs(wlat - b["lat"])))
        c = int(np.argmin(np.abs(wlon - b["lon"])))
        out.append({**b, "row": r, "col": c, "dem_m": float(dem[r, c])})
    return out
