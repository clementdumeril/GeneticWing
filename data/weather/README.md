# Weather grids of real days

Each `<site>_<date>.npz` holds the archived forecast of one day (08:00 to 19:00 local time) on a 40 km x 30 km grid
with a 2.5 km step, centred on the site, as written by `geneticwing.weather.fetch_day`:

- DWD ICON-D2 (2.2 km): surface sensible heat flux, 2 m temperature and dew point, low cloud cover, precipitation,
  temperature and geopotential height from 975 to 700 hPa, wind at 925 hPa;
- NOAA GFS (0.25 deg): boundary-layer height at the site, to check the parcel method.

| File | Day | Midday weather (14:00, mean of the grid) |
| --- | --- | --- |
| `issoudun_2025-07-12.npz` | strong, blue | w* 2.9 m/s, z_i 2,280 m (GFS 2,450), no low cloud, wind 5.6 m/s |
| `issoudun_2025-08-02.npz` | medium, cumulus | w* 2.2 m/s, z_i 1,730 m (GFS 1,460), cloud base 1,550 m, 37 % low cloud, wind 4.3 m/s |
| `issoudun_2025-06-22.npz` | windy, shallow | w* 1.9 m/s, z_i 890 m (GFS 1,525), 12 % low cloud, wind 6.7 m/s |

Wind at 925 hPa; z_i by the parcel method, the GFS boundary-layer height at the site in brackets. The two disagree most
on the windy day, where mechanical mixing deepens GFS's layer beyond the dry thermals' top.

Issoudun-Le Fay (46.89 N, 2.04 E) is a gliding centre in flat country (ground 123 to 203 m in the grid).

## Content

| Key | Shape | Unit |
| --- | --- | --- |
| `x`, `y` | (17,), (13,) | m east and north of the site |
| `hours` | (12,) | local time (Europe/Paris), 8 to 19 |
| `lat0`, `lon0`, `site`, `date` | () | site's position in degrees, its name, the day |
| `elevation` | (13, 17) | m above sea level |
| `sensible_heat_flux` | (12, 13, 17) | W/m², **negative** when the ground heats the air |
| `temperature_2m`, `dew_point_2m`, `temperature_<level>hPa` | (12, 13, 17) | degrees C |
| `geopotential_height_<level>hPa` | (12, 13, 17) | m above sea level |
| `wind_speed_925hPa`, `wind_direction_925hPa` | (12, 13, 17) | km/h, and degrees the wind comes from |
| `cloud_cover_low`, `precipitation` | (12, 13, 17) | %, mm |
| `gfs_boundary_layer_height` | (12,) | m above ground, at the site |

Fields are indexed (hour, y, x); the levels are 975, 950, 925, 900, 850, 800 and 700 hPa. No value is missing.

## Use

w*, z_i and the cloud base are not stored; `ConvectiveDay.load` computes them and converts the wind to m/s, east and
north:

```python
from pathlib import Path
from geneticwing.weather import ConvectiveDay, weather_task

day = ConvectiveDay.load(Path("data/weather/issoudun_2025-07-12.npz"))
task = weather_task(day, 0)  # a random 20 km route in the thermals of that day
```

`fetch_day(site, date)` downloads another day; it returns the file as it is when it exists. A new site needs its
coordinates in `SITES` ([`weather.py`](../../src/geneticwing/weather.py)). How the grids are used and what they do not
say: [dataset card](../../docs/DATASET_CARD.md#weather-grids).

## License

Data: Open-Meteo historical forecast API (https://open-meteo.com), licensed CC BY 4.0; ICON-D2 from Deutscher
Wetterdienst, GFS from NOAA.
