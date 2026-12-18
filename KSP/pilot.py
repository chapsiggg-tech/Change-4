"""Переход от приборов KSP к состоянию плоской модели. Нет таблиц миссии."""
from math import hypot, isfinite, sqrt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Модель'))
import model


class Pilot:
    def __init__(self, params, mean_height):
        self.params = params
        self.initial_ground = mean_height - params.height
        self.phase = 'brake'
        self.hover_start = None
        self.force = 0.0

    def update(self, t, dt, ground, mean, up, north, east, mass, available):
        if not all(map(isfinite, [t, dt, ground, mean, up, north, east, mass, available])):
            raise ValueError('Некорректные показания приборов')
        if dt <= 0 or available <= 0 or mass <= 0:
            raise ValueError('Проверьте время, тягу и массу')
        p = self.params
        radius = p.radius + mean
        # Вверху отсчитываем высоту от начального уровня грунта, а не от кратеров.
        relative = mean - self.initial_ground
        x = min(1, max(0, (min(relative, ground) - 3000) / 7000))
        h = ground + x*x*(3 - 2*x)*(relative - ground)
        # Для вычисления гравитации нужен радиус от центра, а не высота над грунтом.
        local = p._replace(radius=radius-h)
        state = model.State(h, 0, up, east + p.omega*radius, mass)
        if self.phase == 'brake' and model.reached(state, 'brake', local):
            self.phase = 'approach'
        if self.phase == 'approach' and model.reached(state, 'approach', local) and abs(north) <= p.speed_tol:
            self.phase = 'hover'
            self.hover_start = t
        if self.phase == 'hover' and t - self.hover_start >= p.duration:
            self.phase = 'terminal'

        radial, tangent = model.control(state, self.phase, local)
        goal, _ = model.target(h, self.phase, local)
        # В модели нет северной оси. Гасим дрейф только в пределах свободной тяги.
        limit = min(p.force, available)
        spare = sqrt(max(0, limit**2 - radial**2 - tangent**2))
        cross = max(-spare, min(spare, -mass*north/p.tau))
        requested = hypot(radial, cross, tangent)
        direction = (radial, cross, tangent) if requested > 1 else (1, 0, 0)

        # В игре есть задержка поворота и рельеф: отдельная страховка у поверхности.
        net = limit/mass - p.mu/radius**2
        if net <= 0:
            raise RuntimeError('Недостаточная тяга для зависания')
        urgent = up < -2 and up**2/(2*net) + 2*abs(up) >= ground - 2
        if urgent:
            direction = (1, 0, 0)
            self.force = limit
        else:
            # За секунду меняем команду не более чем на половину предела.
            change = 0.5 * limit * min(dt, 0.3)
            self.force += max(-change, min(change, requested-self.force))
            self.force = min(self.force, limit)
        return direction, self.force, h, goal, requested, urgent
