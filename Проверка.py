"""Проверка независимости расчёта. Запуск из корня проекта без игры."""
import csv
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root/'Сравнение'))
import compare
from model import simulate, save, check

with tempfile.TemporaryDirectory() as folder:
    first = Path(folder)/'start.csv'
    with (root/'Сравнение'/'telemetry.csv').open(encoding='utf-8-sig') as src:
        first.write_text(src.readline()+src.readline(), encoding='utf-8')
    p = compare.start_conditions(first)
    compare.HISTORY.clear()
    result = simulate(p)
    check(result,p)
    path = Path(folder)/'result.csv'
    save(result,path)
    assert path.read_bytes() == (compare.RESULTS/'prediction.csv').read_bytes()
    print('Прогноз совпал без продолжения телеметрии и без исторических точек.')
    for hold, duration in [(p.hold,p.duration),(70,8),(110,15)]:
        params = p._replace(hold=hold,duration=duration)
        rows = simulate(params)
        start = next(r for r in rows if r[-1]=='hover')
        end = next(r for r in rows if r[-1]=='terminal')
        assert abs(start[1]-hold) <= params.height_tol + 1e-7
        assert abs(end[0]-start[0]-duration)<1e-6
        print(f'{hold} м, {duration} с: касание через {rows[-1][0]:.3f} с')
