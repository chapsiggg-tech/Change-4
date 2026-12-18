"""Посадка на штатной Муне, KSP 1, kRPC. Выполняется только при явном запуске."""
import csv
import time
from datetime import datetime
from math import hypot, pi, isfinite
from pathlib import Path

from reconstruction import Reconstruction

from plan import HOLD, DURATION, MAX_THRUST


def check_start(conn, vessel, body, flight, engines):
    if body.name != 'Mun':
        raise ValueError('Для этого сценария нужна Муна.')
    if len(engines) != 1 or not engines[0].part.name.startswith('liquidEngine3'):
        raise ValueError('Нужен один двигатель Terrier.')
    if not vessel.parts.with_name('landingLeg1'):
        raise ValueError('Установите посадочные опоры.')
    if abs(flight.vertical_speed) > 30 or flight.horizontal_speed < 300:
        raise ValueError('Нужен почти горизонтальный орбитальный полёт.')
    if conn.krpc.paused or conn.space_center.warp_factor or vessel.packed:
        raise ValueError('Снимите паузу и включите обычную скорость игры.')


def wait_for_height(conn, vessel, body, flight, engines, ap):
    sc = conn.space_center
    deadline = time.monotonic() + 600
    next_message = 0
    while True:
        if sc.active_vessel != vessel:
            raise ValueError('Активный корабль изменился.')
        if conn.krpc.paused or sc.warp_factor or vessel.packed:
            raise ValueError('Снимите паузу и включите скорость 1×.')
        if vessel.control.throttle > 0.001:
            raise ValueError('При ожидании старта газ должен быть нулевым.')
        now = time.monotonic()
        if now >= deadline:
            raise RuntimeError('За 10 минут подходящей высоты не было. Проверьте орбиту.')
        height = flight.surface_altitude
        if now >= next_message:
            print(f'Над грунтом: {height:.0f} м. Автостарт при 14 500–15 500 м. '
                  'Отмена: Ctrl+C.', flush=True)
            next_message = now + 3
        if 14500 <= height <= 15500 and ap.error < 4:
            check_start(conn, vessel, body, flight, engines)
            return
        time.sleep(0.15)


def engage(ap, enabled):
    # Разные версии сервера kRPC предоставляют свойство либо две команды.
    if hasattr(type(ap), 'engaged') or hasattr(ap, 'engaged'):
        ap.engaged = enabled
    elif enabled:
        ap.engage()
    else:
        ap.disengage()


def warp_index(phase, elapsed, height, speed, urgent, ceiling):
    # Индексы физического ускорения KSP: 0 = 1×, 1 = 2×, 3 = 4×.
    if elapsed < 5 or urgent or height <= 2000:
        return 0
    if phase == 'main_braking' and height > 6000 and speed > 150:
        return min(3, ceiling)
    if phase in ('main_braking', 'attitude_transition', 'approach'):
        return min(1, ceiling)
    return 0


def land(conn, data, fast=True):
    sc = conn.space_center
    vessel = sc.active_vessel
    body = vessel.orbit.body
    frame = body.reference_frame
    local = vessel.surface_reference_frame
    flight = vessel.flight(frame)
    engines = vessel.parts.engines
    check_start(conn, vessel, body, flight, engines)
    engine = engines[0]
    ap, controls = vessel.auto_pilot, vessel.control
    writer = csv.writer(data)
    writer.writerow(('ut_s body h_m vz_m_s vh_m_s mass_kg thrust_N isp_s situation phase '
                     'latitude_deg longitude_deg mean_h_m control_h_m north_m_s east_m_s '
                     'target_vz_m_s requested_N command_N emergency error_deg warp_rate target_h_m target_vh_m_s site_lat site_lon').split())

    def velocity():
        return sc.transform_direction(vessel.velocity(frame), frame, local)

    def check_orbit():
        _, north, east = velocity()
        if abs(flight.latitude) > 1 or east < 300 or abs(north) > 5:
            raise ValueError('Нужна прямая экваториальная орбита на восток, наклон 0°.')

    check_orbit()
    if not 14000 <= flight.mean_altitude <= 21000:
        raise ValueError(f'Над сферой {flight.mean_altitude:.0f} м. Задайте полуось 218000 м.')
    warp = 0
    ceiling = 3 if fast else 0
    try:
        controls.throttle = 0
        controls.sas = False
        controls.gear = True
        engine.active = True
        ap.reference_frame = local
        ap.target_direction = (0, 0, -1)
        engage(ap, True)
        deadline = time.monotonic() + 45
        while True:
            error = ap.error
            if isfinite(error) and error < 4:
                break
            if time.monotonic() > deadline:
                raise RuntimeError('Не удалось развернуть корабль.')
            time.sleep(0.1)
        wait_for_height(conn, vessel, body, flight, engines, ap)
        check_orbit()
        if vessel.available_thrust < MAX_THRUST:
            raise ValueError(f'Для опыта требуется тяга не менее {MAX_THRUST:g} Н.')
        start = last = sc.ut
        logged = start - 1
        previous = ''
        pilot = None
        while True:
            time.sleep(0.04 / (warp + 1))
            now = sc.ut
            dt = now - last
            if dt < 0 or sc.active_vessel != vessel or sc.rails_warp_factor or vessel.packed:
                raise RuntimeError('Изменился корабль, время или режим полёта.')
            if dt == 0:
                continue
            last = now
            situation = vessel.situation.name
            if situation == 'landed':
                controls.throttle = 0
            if now-start > 2000:
                raise RuntimeError('Вышло время спуска.')
            ground, mean = flight.surface_altitude, flight.mean_altitude
            if pilot is None and not 14500 <= ground <= 15500:
                wait_for_height(conn, vessel, body, flight, engines, ap)
                check_orbit()
                start = last = sc.ut
                continue
            up, north, east = velocity()
            mass, isp, actual = vessel.mass, engine.specific_impulse, vessel.thrust
            if pilot is None:
                start = now
                pilot = Reconstruction(body, flight, ground, mean, hypot(north,east))
            if situation == 'landed':
                phase, h, goal, requested, force, urgent = 'touchdown', ground, '', 0, 0, False
            else:
                available = vessel.available_thrust
                direction, force, h, goal, requested, urgent = pilot.update(
                    now-start, dt, ground, mean, up, north, east, mass, available)
                phase = pilot.phase
                ap.target_direction = direction
                controls.throttle = force/available
            # При запаздывании управляющего цикла снижаем ускорение до конца полёта.
            if warp and dt > 0.4:
                ceiling = 1 if warp > 1 else 0
            if urgent or min(ground, h) <= 2000:
                ceiling = 0
            desired = warp_index(phase, now-start, min(ground,h), hypot(north,east), urgent, ceiling)
            if phase != previous or now-logged >= 0.25 or urgent or desired != warp:
                writer.writerow([now, body.name, ground, up, hypot(north,east), mass, actual,
                    isp, situation, phase, flight.latitude, flight.longitude, mean, h, north,
                    east, goal, requested, force, int(urgent), ap.error if phase!='touchdown' else '', sc.warp_rate,
                    getattr(pilot,'target',''), getattr(pilot,'side',''), *(pilot.site or ('',''))])
                data.flush()
                if phase != previous:
                    print(f'{now-start:.1f} с | {phase} | {ground:.1f} м', flush=True)
                logged, previous = now, phase
            if desired != warp:
                sc.physics_warp_factor = desired
                warp = desired
                print(f'Физическое ускорение: {warp+1}×', flush=True)
            elif not warp and sc.physics_warp_factor:
                sc.physics_warp_factor = 0
            if situation == 'landed':
                print('KSP подтвердила посадку.')
                return
    finally:
        try:
            controls.throttle = 0
        finally:
            try:
                sc.physics_warp_factor = 0
            finally:
                engage(ap, False)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--normal', action='store_true', help='Весь полёт на 1×')
    args = parser.parse_args()
    print(f"Реконструкция Чанъэ-4 | 244 м на СЗ | зависание {HOLD:g} м, {DURATION:g} с")
    import krpc
    folder = Path(__file__).resolve().parent/'Новые полёты'
    folder.mkdir(exist_ok=True)
    path = folder/datetime.now().strftime('history_%Y%m%d_%H%M%S.csv')
    with krpc.connect(name='Chang-e 4: historical reconstruction') as conn:
        with path.open('x', newline='', encoding='utf-8') as data:
            print('Телеметрия:', path, flush=True)
            land(conn, data, fast=not args.normal)


if __name__ == '__main__':
    try:
        main()
    except ModuleNotFoundError as exc:
        if exc.name != 'krpc':
            raise
        raise SystemExit('Запустите через Python с клиентом krpc.')
    except ConnectionError:
        raise SystemExit('Нет связи с kRPC. Проверьте сервер в игре.')
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))
