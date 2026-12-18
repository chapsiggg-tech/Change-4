"""Самостоятельная посадка на гладкую сферу. Только стандартный Python.
Единицы СИ. Для запуска достаточно скопировать один этот файл.
"""
import csv
from math import hypot, sqrt, isfinite
from pathlib import Path
from typing import NamedTuple, Optional

G0 = 9.80665


class Parameters(NamedTuple):
    # Значения по умолчанию описывают самостоятельный учебный пример.
    radius: float = 250_000.0
    mu: float = 1.0e11
    omega: float = 0.0          # угловая скорость поверхности, рад/с
    height: float = 16_000.0
    vertical: float = 0.0
    horizontal: Optional[float] = None    # относительно поверхности, None для круговой орбиты
    mass: float = 2_000.0
    dry: float = 1_100.0
    force: float = 8_000.0      # максимальная тяга, Н
    isp: float = 330.0          # удельный импульс, с


    # Настройки автономного примера. При проверке передаются снаружи.
    hold: float = 80.0             # высота удержания, м
    duration: float = 10.0         # время удержания, с
    touch: float = 1.0             # цель у поверхности, м/с
    tau: float = 2.0               # время коррекции, с
    braking_fraction: float = 1/3  # доля стартового ускорения
    slowing_fraction: float = 0.5  # доля поверхностной гравитации
    start_fraction: float = 0.5    # порог переключения на снижение
    height_tol: float = 0.1        # допуск по высоте, м
    speed_tol: float = 0.1         # допуск по скорости, м/с
    terminal_scale: float = 4.0    # длина торможения в единицах touch·tau
    hold_response: float = 2.0     # время возврата к уровню в единицах tau
    timeout: float = 2000.0        # максимальная длительность, с


STEP = 0.1


class State(NamedTuple):
    h: float      # высота над сферой
    phi: float    # полярный угол
    w: float      # скорость вверх
    u: float      # инерциальная касательная скорость
    mass: float


def relative(s, p):
    """Скорость относительно поверхности на экваторе, со знаком."""
    return s.u - p.omega * (p.radius + s.h)


def derivatives(s, radial, tangent, p):
    """Формула (4). Проекции тяги в ньютонах."""
    r = p.radius + s.h
    return (s.w, s.u / r,
            radial / s.mass - p.mu / r**2 + s.u**2 / r,
            tangent / s.mass - s.w * s.u / r,
            -hypot(radial, tangent) / (G0 * p.isp))


def target(h, phase, p):
    """Задание вертикальной скорости и его производная по высоте."""
    if phase == 'brake':
        return 0.0, 0.0
    if phase == 'approach' and h > p.hold:
        a = p.mu / p.radius**2 * p.slowing_fraction
        root = sqrt((a * p.tau)**2 + 2 * a * (h - p.hold))
        return a * p.tau - root, -a / root
    if phase == 'terminal':
        length = p.terminal_scale * p.touch * p.tau
        h = max(0.0, h)
        return -p.touch * (1 + h / (h + length)), -p.touch * length / (h + length)**2
    # Вблизи уровня зависания возвращаемся к нему с обеих сторон.
    return (p.hold - h) / (p.hold_response * p.tau), -1 / (p.hold_response * p.tau)


def control(s, phase, p):
    """Из (4) находим нужные компоненты силы. Приоритет у вертикали."""
    r = p.radius + s.h
    goal, slope = target(s.h, phase, p)
    dw = (goal - s.w) / p.tau + slope * s.w
    limit = p.force / p.mass * p.braking_fraction
    # d(u − ωr)/dt = du/dt − ωw
    du = p.omega * s.w + max(-limit, min(limit, -relative(s, p) / p.tau))

    radial = s.mass * (dw + p.mu / r**2 - s.u**2 / r)
    radial = min(p.force, max(0.0, radial))
    budget = sqrt(max(0.0, p.force**2 - radial**2))
    tangent = s.mass * (du + s.w * s.u / r)
    return radial, max(-budget, min(budget, tangent))


def rk4(s, dt, phase, p, controller=control):
    """Один шаг. Тягу определяем заново для каждой из четырёх оценок."""
    def rate(point):
        return derivatives(point, *controller(point, phase, p), p)

    def shift(k, time):
        return State(*(x + time * dx for x, dx in zip(s, k)))

    k1 = rate(s)
    k2 = rate(shift(k1, dt / 2))
    k3 = rate(shift(k2, dt / 2))
    k4 = rate(shift(k3, dt))
    average = [(a + 2*b + 2*c + d) / 6 for a, b, c, d in zip(k1, k2, k3, k4)]
    return shift(average, dt)


def reached(s, phase, p):
    if phase == 'brake':
        # Сравниваем время гашения скорости и время вертикального манёвра.
        braking_time = abs(relative(s, p)) / (p.force / p.mass * p.braking_fraction)
        descent_time = sqrt(2 * max(0, s.h - p.hold) / (p.mu / p.radius**2 * p.slowing_fraction))
        return braking_time <= descent_time * p.start_fraction
    if phase == 'approach':
        return abs(s.h - p.hold) <= p.height_tol and hypot(relative(s, p), s.w) <= p.speed_tol
    return s.h <= 0


def simulate(p=Parameters(), step=STEP):
    """Орбита → торможение → снижение → зависание → посадка."""
    if any(v is None or not isfinite(v) for key,v in p._asdict().items()
           if key != 'horizontal' or v is not None):
        raise ValueError('Некорректные параметры')
    if min(p.radius, p.mu, p.isp) <= 0:
        raise ValueError('Проверьте радиус, гравитационный параметр и удельный импульс')
    if not 0 <= p.duration < p.timeout or min(p.tau, p.touch, p.height_tol, p.speed_tol,
            p.terminal_scale, p.hold_response, p.start_fraction) <= 0:
        raise ValueError('Проверьте параметры управления и длительность зависания')
    if not (0 < p.braking_fraction <= 1 and 0 < p.slowing_fraction <= 1):
        raise ValueError('Доли ускорения должны быть в диапазоне (0, 1]')
    if not 0 < step <= p.tau / 2 or not 0 < p.hold < p.height:
        raise ValueError('Проверьте шаг и высоты')
    if not 0 < p.dry < p.mass or p.force <= p.mass * p.mu / p.radius**2:
        raise ValueError('Проверьте запас топлива и тягу')
    r = p.radius + p.height
    u = sqrt(p.mu / r) if p.horizontal is None else p.horizontal + p.omega * r
    s = State(p.height, 0.0, p.vertical, u, p.mass)
    t = 0.0
    rows = []
    for phase in ('brake', 'approach', 'hover', 'terminal'):
        end = t + p.duration if phase == 'hover' else p.timeout
        while t < end:
            if phase != 'hover' and reached(s, phase, p):
                break
            radial, tangent = control(s, phase, p)
            rows.append((t, *s, radial, tangent, phase))
            dt = min(step, end - t)
            nxt = rk4(s, dt, phase, p)

            # Если внутри шага закончился этап, находим время события.
            if phase != 'hover' and reached(nxt, phase, p):
                lo, hi = 0.0, dt
                for _ in range(35):
                    mid = (lo + hi) / 2
                    if reached(rk4(s, mid, phase, p), phase, p):
                        hi = mid
                    else:
                        lo = mid
                dt = hi
                nxt = rk4(s, dt, phase, p)

            if nxt.mass < p.dry or not all(map(isfinite, nxt)):
                raise ArithmeticError('Топливо исчерпано или состояние некорректно')
            if phase != 'terminal' and nxt.h <= 0:
                raise ArithmeticError('Преждевременное касание')
            if t + dt <= t:
                raise ArithmeticError('Слишком малый шаг')
            t += dt
            s = nxt
        if t >= p.timeout:
            raise TimeoutError('Манёвр не завершён')
    rows.append((t, 0.0, s.phi, s.w, s.u, s.mass, 0.0, 0.0, 'contact'))
    return rows


def check(rows, p):
    """Три проверки без внешних измерений."""
    s = State(p.height, 0, 0, sqrt(p.mu / (p.radius + p.height)), p.mass)
    for _ in range(1000):
        s = rk4(s, 0.1, '', p, lambda point, phase, p: (0, 0))
    assert abs(s.h - p.height) < 1e-6 and abs(s.w) < 1e-7
    assert abs(s.phi - 100 * s.u / (p.radius + p.height)) < 1e-9
    # Независимая сверка по импульсу тяги из сохранённых отсчётов.
    impulse = 0.0
    for a, b in zip(rows, rows[1:]):
        impulse += (b[0] - a[0]) * (hypot(a[6], a[7]) + hypot(b[6], b[7])) / 2
        assert a[0] < b[0] and a[5] >= b[5] >= p.dry
        assert hypot(a[6], a[7]) <= p.force + 1e-7
    used = p.mass - rows[-1][5]
    assert abs(impulse / (G0 * p.isp) - used) < 0.001 * used
    assert rows[-1][1] == 0 and hypot(rows[-1][3], rows[-1][4] - p.omega * p.radius) <= p.touch + 0.01


def save(rows, file):
    with file.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow('time height angle up side mass radial tangent phase'.split())
        writer.writerows(rows)

if __name__ == '__main__':
    p = Parameters()
    rows = simulate(p)
    check(rows, p)
    file = Path(__file__).with_name('trajectory.csv')
    save(rows, file)
    for dt in (2*STEP, STEP, STEP/2, STEP/4):
        test = rows if dt == STEP else simulate(p, dt)
        last = test[-1]
        print(f'Шаг {dt:g} с, время {last[0]:.6f} с, расход {p.mass-last[5]:.6f} кг, '
              f'скорость {hypot(last[3], last[4]):.6f} м/с')
    print(file)

