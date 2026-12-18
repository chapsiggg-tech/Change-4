"""Игровая реконструкция. Не импортирует и не изменяет математическую модель."""
from math import hypot, sqrt, tanh, isfinite
from plan import HOLD, DURATION, MAX_THRUST, reference, descent_speed, choose_site, distance_to_site, move_northwest, offset


class Reconstruction:
    def __init__(self, body, flight, ground, mean, speed):
        self.body, self.flight = body, flight
        self.initial_height, self.speed = ground, speed
        self.initial_terrain = mean - ground
        self.force = 0.0
        self.north_start = self.turn = self.site = self.settled = None
        self.final = False
        self.phase = 'main_braking'

    def update(self, t, dt, ground, mean, up, north, east, mass, available):
        if not all(map(isfinite, (t,dt,ground,mean,up,north,east,mass,available))) or min(dt,mass,available)<=0:
            raise ValueError('Проверьте телеметрию и тягу')
        phase, target, goal, az, side, ax = reference(t,self.initial_height,self.speed)
        # Плавно переходим от высоты над исходным уровнем к высоте над грунтом.
        relative = mean-self.initial_terrain
        x = min(1,max(0,(min(ground,relative)-5500)/6500))
        h = ground + x*x*(3-2*x)*(relative-ground)
        vn, ve, an, ae = 0, side, 0, ax
        # Разворот от восточного торможения к северному смещению.
        if t >= 480:
            x = min(1,(t-480)/26)
            blend = x*x*(3-2*x)
            rate = 6*x*(1-x)/26
            vn, ve = side*blend, side*(1-blend)
            an, ae = ax*blend+side*rate, ax*(1-blend)-side*rate
        if ground <= 5635 and self.north_start is None:
            self.north_start = self.flight.latitude,self.flight.longitude,t
        if self.north_start and ground > 4130 and self.turn is None:
            lat,lon,start = self.north_start
            progress = min(1,(t-start)/19)
            aim = offset(self.body,lat,lon,77*progress,0)
            dy,dx = distance_to_site(self.body,self.flight,*aim)
            vn,ve = 77/19 + 2*tanh(dy/8), 2*tanh(dx/8)
            an = ae = 0
        if ground <= 1495 and self.turn is None:
            self.turn = self.flight.latitude,self.flight.longitude,t
        if self.turn and not self.final:
            phase = 'coarse_avoidance'
            vn,ve,an = move_northwest(self.body,self.flight,self.turn,t)
            ae = -an
        if t >= 621 and not self.final:
            phase = 'stabilize'
            if abs(ground-HOLD)<2 and hypot(north,east,up)<0.8:
                if self.settled is None:
                    self.settled = t
                    self.site = choose_site(self.body,self.flight.latitude,self.flight.longitude)
                phase = 'hover'
                if t-self.settled >= DURATION:
                    self.final = True
            else:
                self.settled = None
        if self.final:
            phase = 'fine_avoidance' if ground>30 else 'terminal_descent'
            dy,dx = distance_to_site(self.body,self.flight,*self.site)
            vn,ve = 1.5*tanh(dy/7),1.5*tanh(dx/7)
            an = ae = az = 0
            target,goal = ground,descent_speed(ground)
        self.phase, self.target, self.side = phase,target,hypot(vn,ve)
        r = self.body.equatorial_radius + mean
        g = self.body.gravitational_parameter/r**2
        inertial = east + r*2*3.141592653589793/138984.38
        support = g-(north*north+inertial*inertial)/r
        # Не превращаем ступеньку рельефа в неограниченную поправку ускорения.
        correction = 40*tanh((target-h)/275)
        lift = max(0.1,support+az+0.55*(goal+correction-up))
        an += 0.35*(vn-north)
        ae += 0.35*(ve-east)
        limit = min(MAX_THRUST,available)
        net = limit/mass-g
        if net<=0:
            raise RuntimeError('Недостаточная тяга для зависания')
        urgent = up < -2 and up**2/(2*net)+2*abs(up) >= ground-2
        requested = mass*hypot(lift,an,ae)
        change = 0.5*limit*min(dt,0.3)
        self.force += max(-change,min(change,requested-self.force))
        self.force = min(limit,self.force)
        if urgent:
            self.force = limit
            return (1,0,0),limit,h,goal,requested,True
        return (lift,an,ae),self.force,h,goal,requested,False
