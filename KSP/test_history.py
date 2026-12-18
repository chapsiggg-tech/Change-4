"""Стенд с упрощённым рельефом и задержкой ориентации, без игры."""
from math import sin, cos, hypot, radians, degrees, pi
from types import SimpleNamespace
from reconstruction import Reconstruction
from plan import distance_to_site, DURATION


def test(dt,terrain,lag):
    R,mu,omega = 200000,6.5138398e10,2*pi/138984.38
    def level(lat,lon):
        return terrain*sin(7*radians(lon))
    body = SimpleNamespace(equatorial_radius=R,gravitational_parameter=mu,surface_height=level)
    flight = SimpleNamespace(latitude=0,longitude=0)
    h,w,n,e,m = 15000,0,0,535.4,2130
    pilot = Reconstruction(body,flight,h,h,e)
    t = 0
    axis = (0,0,-1)
    phases = {}
    while t<850:
        ground = h-level(flight.latitude,flight.longitude)
        if ground<=1.8:break
        d,f,*_ = pilot.update(t,dt,ground,h,w,n,e,m,10800)
        assert 0<=f<=7500 and m>1130
        if pilot.phase not in phases:
            phases[pilot.phase]=(t,ground)
            if pilot.phase=='hover':
                dy,dx = distance_to_site(body,flight,*pilot.turn[:2])
                assert dy<0 and dx>0 and abs(hypot(dx,dy)-244)<5
        k=dt/(dt+lag)
        axis=tuple((1-k)*a+k*b/hypot(*d) for a,b in zip(axis,d))
        az,an,ae=[f*x/(m*hypot(*axis)) for x in axis]
        r=R+h
        w+=dt*(az-mu/r**2+((e+omega*r)**2+n*n)/r)
        e+=dt*(ae-w*(e/r+2*omega))
        n+=dt*(an-w*n/r)
        flight.latitude+=degrees(dt*n/r)
        flight.longitude+=degrees(dt*e/r)
        h+=dt*w
        m-=dt*f/(345*9.80665)
        t+=dt
    print(dt,terrain,lag,round(t,2),round(w,2),phases.get('hover'))
    assert 'terminal_descent' in phases and pilot.site is not None
    assert t<850 and -1.6<w<0 and hypot(n,e)<0.5
    assert phases['fine_avoidance'][0]-phases['hover'][0]>=DURATION-0.01


if __name__=='__main__':
    for args in [(.1,0,0),(.1,1500,.3),(.15,-1500,.5),(.2,2500,.6),(.25,-2500,.8)]:
        test(*args)
