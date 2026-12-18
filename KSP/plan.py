"""Задание автопилота KSP. Только для игрового полёта.
Ориентиры: Liu et al., doi:10.1038/s41467-019-12278-3. Время задано командой.
"""
import json
from pathlib import Path
from math import cos, degrees, hypot, radians, sqrt, tanh

INPUTS = json.loads((Path(__file__).resolve().parents[1]/'experiment.json').read_text(encoding='utf-8'))
HOLD = INPUTS['hold']
DURATION = INPUTS['duration']
MAX_THRUST = INPUTS['force']
if not (0 < HOLD < 1495 and 0 < DURATION < 1300 and MAX_THRUST > 0):
    raise ValueError('Проверьте параметры игрового задания')

# План спуска. Время — в игровых секундах, высота — в метрах.
# У каждой точки указываем скорость вверх и скорость вдоль поверхности.
# При снижении скорость вверх отрицательна.


def reference(t, initial_height, initial_speed):
    """Как должны меняться высота и скорость от старта до зависания."""
    # Отдельные горизонтальные скорости оценены по боковому перемещению.
    slow = 77 / 19
    fast = 488 / 55
    points = [
        (0, initial_height, 0, initial_speed),
        (506, 5635, -sqrt(85**2 - slow**2), slow),
        (525, 4130, -sqrt(78**2 - slow**2), slow),
        (566, 1495, -sqrt(51**2 - fast**2), fast),
        (621, HOLD, 0, 0),
    ]
    for start, end in zip(points, points[1:]):
        if t > end[0]:
            continue

        start_time, height0, up0, side0 = start
        end_time, height1, up1, side1 = end
        duration = end_time - start_time
        progress = max(0, (t - start_time) / duration)

        # На Муне гасим боковую скорость равномерно на каждом участке.
        side_speed = side0 + (side1 - side0) * progress
        side_accel = (side1 - side0) / duration

        if start_time == 0:
            phase = 'main_braking' if progress < 0.94 else 'attitude_transition'
            # В начале летим почти горизонтально, затем постепенно снижаемся.
            drop = height0 - height1
            power = -duration * up1 / drop
            height = height0 - drop * progress**power
            up_speed = up1 * progress**(power - 1)
            up_accel = up1 * (power - 1) * progress**(power - 2) / duration
        else:
            phase = 'approach' if start_time < 566 else 'coarse_avoidance'
            # Соединяем соседние точки плавной кривой. Это сохраняет
            # заданные высоты и вертикальные скорости на обоих концах.
            a = 3 * (height1 - height0) - duration * (2 * up0 + up1)
            b = duration * (up0 + up1) - 2 * (height1 - height0)
            x = progress
            height = height0 + duration * up0 * x + a * x * x + b * x**3
            up_speed = up0 + (2 * a * x + 3 * b * x * x) / duration
            up_accel = (2 * a + 6 * b * x) / duration**2

        return phase, height, up_speed, up_accel, side_speed, side_accel

    return 'hover', HOLD, 0, 0, 0, 0


def descent_speed(height):
    """Скорость вверх на последнем участке. Минус означает снижение."""
    return -min(3, max(0.65, 1.5 + (height - 30) * 0.028))


def offset(body, lat, lon, north, east):
    """Переводим небольшое смещение в метрах в широту и долготу."""
    radius = body.equatorial_radius
    parallel = radius * max(0.01, cos(radians(lat)))
    return lat + degrees(north / radius), lon + degrees(east / parallel)


def choose_site(body, lat, lon, spacing=12):
    """Сравниваем девять площадок под модулем и рядом с ним."""
    best_score = float('inf')
    for north in (-spacing, 0, spacing):
        for east in (-spacing, 0, spacing):
            heights = []
            # Проверяем грунт в центре и в четырёх точках вокруг него.
            for dn, de in [(0, 0), (-4, 0), (4, 0), (0, -4), (0, 4)]:
                point = offset(body, lat, lon, north + dn, east + de)
                heights.append(body.surface_height(*point))

            # При близком перепаде высот выбираем место поближе.
            score = max(heights) - min(heights) + 0.004 * hypot(north, east)
            if score < best_score:
                best_score = score
                best_site = offset(body, lat, lon, north, east)
    return best_site


def move_northwest(body, flight, origin, elapsed):
    """От высоты 1495 м до зависания смещаемся на 244 м к северо-западу."""
    lat0, lon0, start = origin
    duration = max(1, 621 - start)
    progress = min(1, (elapsed - start) / duration)

    # Делим путь поровну между севером и западом. Плавно начинаем
    # движение и останавливаемся к концу манёвра.
    distance = 244 / sqrt(2)
    x = progress
    step = distance * x * x * (3 - 2 * x)
    speed = distance * 6 * x * (1 - x) / duration
    acceleration = 0
    if progress < 1:
        acceleration = distance * 6 * (1 - 2 * x) / duration**2

    lat, lon = offset(body, lat0, lon0, step, -step)
    north, east = distance_to_site(body, flight, lat, lon, lat0)
    # Ограничиваем поправку скорости тремя метрами в секунду по каждой оси.
    return speed + 3 * tanh(north / 10), -speed + 3 * tanh(east / 10), acceleration


def distance_to_site(body, flight, lat, lon, base_lat=None):
    """Сколько метров осталось пройти по северной и восточной осям."""
    north = radians(lat - flight.latitude) * body.equatorial_radius
    angle = (lon - flight.longitude + 180) % 360 - 180
    east = radians(angle) * body.equatorial_radius
    if base_lat is None:
        base_lat = flight.latitude
    return north, east * cos(radians(base_lat))
