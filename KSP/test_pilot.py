"""Автономная проверка. Это не телеметрия новой посадки KSP."""
from math import hypot, sin, pi
from pilot import Pilot, model
from plan import INPUTS

p = model.Parameters(**INPUTS,height=15000,horizontal=535.4,mass=2130,isp=345)


def test(dt, terrain, lag):
    pilot = Pilot(p,p.height)
    s = model.State(p.height,0,0,p.horizontal+p.omega*(p.radius+p.height),p.mass)
    axis = (0,0,-1)
    t = 0
    phases = {}
    while t < 1500:
        ground = s.h - terrain*sin(7*(s.phi-p.omega*t))
        if ground <= 1.8:
            break
        previous = pilot.force
        direction,force,h,goal,requested,urgent = pilot.update(
            t,dt,ground,s.h,s.w,0,model.relative(s,p),s.mass,10800)
        phases.setdefault(pilot.phase,t)
        assert 0 <= force <= 7500 and s.mass > p.dry
        assert urgent or abs(force-previous) <= dt*3750+1e-6
        if not terrain:
            assert abs(requested-hypot(*model.control(s,pilot.phase,p)))<1e-6
        # Приближение задержки ориентации; направление фиксируем на весь шаг.
        k = dt/(lag+dt)
        axis = tuple((1-k)*x+k*y/hypot(*direction) for x,y in zip(axis,direction))
        def engine(state,phase,params):
            return force*axis[0]/hypot(*axis), force*axis[2]/hypot(*axis)
        s = model.rk4(s,dt,pilot.phase,p,engine)
        t += dt
    print(f'Шаг {dt}, рельеф {terrain}, задержка {lag}: {t:.2f} с, w={s.w:.3f} м/с')
    assert list(phases)==['brake','approach','hover','terminal']
    assert p.duration-1e-6 <= phases['terminal']-phases['hover'] <= p.duration+dt+1e-6
    assert t<1500 and -2<s.w<0 and abs(model.relative(s,p))<0.3


if __name__=='__main__':
    for case in [(0.1,0,0),(0.1,0,0.5),(0.15,1500,0.5),(0.2,-1500,1),(0.25,2500,1)]:
        test(*case)
