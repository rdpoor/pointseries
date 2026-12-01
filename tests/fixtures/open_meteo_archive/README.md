# Open-Meteo archive fixtures

These files are hand-made in the format the archive API returns, because the
machine that wrote the first tests could not reach the API. Replace
`gelephu_2024-01-01.json` with a recorded response when you can: run

```
curl -s "https://archive-api.open-meteo.com/v1/archive?latitude=26.87&longitude=90.49&start_date=2024-01-01&end_date=2024-01-02&hourly=temperature_2m,shortwave_radiation,precipitation,wind_speed_100m&timezone=GMT&wind_speed_unit=ms"
```

then put two nulls back by hand, as the tests expect: `temperature_2m` at
`2024-01-01T05:00` and `shortwave_radiation` at `2024-01-01T13:00`.

- `gelephu_2024-01-01.json`: one day at Gelephu (end_date one day later, so
  48 hours), four variables.
- `error.json`: the API's error shape.
