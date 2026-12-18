"""Запуск независимого расчёта по стартовой строке и сравнение с полётом."""
import json
import sys
import csv
import re
from math import hypot, ceil, pi
from pathlib import Path
from typing import NamedTuple
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'Модель'))
from model import Parameters, simulate, check, save

RESULTS = ROOT / 'Результаты'
HISTORY = {5635: 85, 4130: 78, 1495: 51, 30: 1.5}
LEVELS = [5635, 4130, 1495, 100, 30]


class Point(NamedTuple):
    time: float
    height: float
    up: float
    side: float
    mass: float
    thrust: float
    speed: float


def start_conditions(path):
    """Решателю передаём числа. Из файла нужен только первый отсчёт."""
    with path.open(encoding='utf-8-sig') as file:
        first = next(csv.DictReader(file))
    if first['body'] != 'Mun' or abs(float(first['latitude_deg'])) > 1:
        raise ValueError('Нужен экваториальный прямой старт на Муне')
    # Характеристики тела и аппарата взяты из описания опыта.
    # vh_m_s — модуль. Для прямого старта на восток берём знак плюс.
    # Задание эксперимента отделено от измеренных результатов.
    inputs = json.loads((ROOT.parent / 'experiment.json').read_text(encoding='utf-8'))
    return Parameters(**inputs, isp=float(first['isp_s']),
                      height=float(first['h_m']), mass=float(first['mass_kg']),
                      vertical=float(first['vz_m_s']), horizontal=float(first['vh_m_s']))


def read(path, p=None):
    """p задан только при чтении расчёта. Обе скорости приводим к поверхности."""
    game = p is None
    with path.open(encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    if len(rows) < 2:
        raise ValueError(f'Нет данных в {path}')
    if not game and rows[-1]['phase'] != 'contact':
        raise ValueError('Модель не завершила спуск')
    if game and rows[-1]['situation'] != 'landed':
        raise ValueError('Посадка в журнале не подтверждена')
    start = float(rows[0]['ut_s']) if game else 0
    points = []
    for row in rows:
        if game:
            t, h, w, u, mass, force = [float(row[key]) for key in
                ('ut_s','h_m','vz_m_s','vh_m_s','mass_kg','thrust_N')]
        else:
            t, h, w, u, mass = [float(row[key]) for key in
                ('time','height','up','side','mass')]
            u -= p.omega * (p.radius + h)
            force = hypot(float(row['radial']), float(row['tangent']))
        points.append(Point(t-start, h, w, abs(u), mass, force, hypot(w,u)))
    if any(not np.isfinite(p).all() for p in points):
        raise ValueError('Нечисловые значения в записи')
    if any(b.time <= a.time for a,b in zip(points,points[1:])):
        raise ValueError('Время должно возрастать')
    return points


def crossing(points, height):
    """Первое пересечение сверху вниз между соседними отсчётами."""
    for a,b in zip(points,points[1:]):
        if a.height >= height > b.height:
            f = (a.height - height) / (a.height - b.height)
            return Point(*(x + f*(y-x) for x,y in zip(a,b)))
    raise ValueError(f'Нет отметки {height} м')



def milestones(points):
    return [crossing(points, h) for h in LEVELS] + [points[-1]]


def last100(points):
    start = crossing(points, 100)
    tail = [p for p in points if p.time > start.time]
    return [p._replace(time=p.time - start.time) for p in [start] + tail]


def percent(value, base):
    if base == 0:
        raise ValueError('Процент от нулевой базы не определён')
    return 100 * abs(value - base) / abs(base)


def area(times, values):
    """Площадь между ломаной и нулём. Знаки отклонений не компенсируются."""
    total = 0
    for i, (a, b) in enumerate(zip(values, values[1:])):
        dt = times[i + 1] - times[i]
        if a * b < 0:
            # При пересечении нуля получаем два треугольника.
            total += dt * (a * a + b * b) / (2 * (abs(a) + abs(b)))
        else:
            total += dt * (abs(a) + abs(b)) / 2
    return total


def curve_error(model, ksp, field):
    """Сравниваем кривые только там, где есть обе записи."""
    end = min(model[-1].time, ksp[-1].time)
    times = sorted({p.time for p in model + ksp if p.time <= end})

    def interpolate(points):
        if field == 'used':
            # Расход с момента старта исключает разность стартовых масс.
            values = [points[0].mass - p.mass for p in points]
        else:
            values = [getattr(p, field) for p in points]
        return np.interp(times, [p.time for p in points], values)

    reference = interpolate(model)
    difference = interpolate(ksp) - reference
    base = area(times, reference)
    if base == 0:
        raise ValueError('Процент не определён при нулевой площади')
    return 100 * area(times, difference) / base


def impulse(points):
    """Интеграл модуля тяги методом трапеций, Н·с."""
    return sum((b.time - a.time) * (a.thrust + b.thrust) / 2
               for a, b in zip(points, points[1:]))


def save_results(model, ksp, errors):
    """Один файл с отклонениями и один с контрольными точками."""
    with (RESULTS / 'Итоги.csv').open('w', encoding='utf-8-sig', newline='') as file:
        out = csv.writer(file)
        out.writerow(['Показатель', 'Модель', 'KSP', 'Различие относительно М, %'])
        for label, field in [('Высота', 'height'), ('Горизонтальная скорость', 'side'),
                             ('Масса', 'mass'), ('Израсходовано с начала спуска', 'used'), ('Полная скорость', 'speed'),
                             ('Высота от 100 м', 'final')]:
            out.writerow([label + ' (кривая)', '', '', round(errors[field], 7)])
        mean_error = (errors['height'] + errors['side'] + errors['mass']) / 3
        out.writerow(['Среднее трёх отклонений', '', '', round(mean_error,7)])
        for label, measure in [('Время, с', lambda r: r[-1].time),
                               ('Импульс тяги, Н·с', impulse),
                               ('Конечная масса, кг', lambda r: r[-1].mass),
                               ('Расход, кг', lambda r: r[0].mass - r[-1].mass)]:
            a, b = measure(model), measure(ksp)
            out.writerow([label, round(a, 7), round(b, 7), round(percent(b, a), 7)])

    with (RESULTS / 'Отметки.csv').open('w', encoding='utf-8-sig', newline='') as file:
        out = csv.writer(file)
        out.writerow(['Высота, м', 'Время М, с', 'Время KSP, с', 'Время, откл. %',
                      'Скорость М, м/с', 'Скорость KSP, м/с', 'Скорость KSP к М, %',
                      'История, м/с', 'М к истории, %', 'KSP к истории, %','|Δ скорости|, м/с','Метрика скорости'])
        for h, a, b in zip(LEVELS, milestones(model), milestones(ksp)):
            row = [h, a.time, b.time, percent(b.time, a.time),
                   a.speed, b.speed, percent(b.speed, a.speed) if h in HISTORY and a.speed else None]
            if h in HISTORY:
                v = HISTORY[h]
                row.extend([v, percent(a.speed, v), percent(b.speed, v)])
            else:
                row.extend(['', '', ''])
            # Четыре опубликованные отметки сравниваем в процентах и м/с.
            # Для входа в зависание оцениваем остаточную скорость в м/с.
            row.extend([abs(b.speed-a.speed), 'м/с и %' if h in HISTORY else 'м/с (подход к зависанию)'])
            out.writerow([round(x, 7) if isinstance(x, float) else x for x in row])



def hover_start(path, game):
    with path.open(encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    field = 'ut_s' if game else 'time'
    for p in rows:
        if p["phase"] == "hover":
            return float(p[field]) - float(rows[0][field])
    raise ValueError("Нет этапа зависания")


def main():
    log = ROOT / 'telemetry.csv'
    p = start_conditions(log)
    if p.duration <= 0:
        raise ValueError("Для графика зависания требуется ненулевая выдержка")
    rows = simulate(p)
    check(rows, p)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / 'prediction.csv'
    save(rows, path)
    (RESULTS/"Параметры.json").write_text(json.dumps(p._asdict(),indent=2),encoding="utf-8")

    # Весь журнал открываем только после завершения прогноза.
    model = read(path, p)
    ksp = read(log)
    with log.open(encoding='utf-8-sig') as stream:
        measured = list(csv.DictReader(stream))
    holds = []
    with (RESULTS/'Зависание.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Серия','Задание, м','Задание, с','Время, с','Мин., м','Макс., м','Макс. |w|','Макс. |q|','Макс. ошибка высоты, м','Макс. ошибка высоты, %','Ошибка длительности, %'])
        for name, pts, phases in [('М',model,[r[-1] for r in rows]),('KSP',ksp,[r['phase'] for r in measured])]:
            i = phases.index('hover')
            j = next(k for k in range(i,len(pts)) if phases[k]!='hover')
            section = pts[i:j]
            # Последняя граница — первый отсчёт нового этапа. Сдвигаем часы, не высоту.
            holds.append([v._replace(time=v.time-pts[i].time) for v in pts[i:j+1]])
            peak = max(abs(v.height-p.hold) for v in section)
            duration = pts[j].time-pts[i].time
            writer.writerow([name,p.hold,p.duration,duration,
                min(v.height for v in section),max(v.height for v in section),
                max(abs(v.up) for v in section),max(v.side for v in section),peak,100*peak/p.hold,percent(duration,p.duration)])
    hover = (hover_start(path, False), hover_start(log, True))
    errors = {}
    for field in ['height', 'side', 'mass', 'used', 'speed']:
        errors[field] = curve_error(model, ksp, field)
    errors['final'] = curve_error(last100(model), last100(ksp), 'height')
    errors['hover'] = curve_error(*holds, 'height')
    save_results(model, ksp, errors)
    with (RESULTS/'Итоги.csv').open('a', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Высота при зависании (кривые от входа в режим)', '', '', errors['hover']])
        for name, a, b in [('Начало зависания, с',*hover),
                           ('Длительность зависания, с',holds[0][-1].time,holds[1][-1].time)]:
            writer.writerow([name,a,b,percent(b,a)])
    draw_graphs(model, ksp, hover, errors, p)
    print(f'Модель {model[-1].time:.3f} с, KSP {ksp[-1].time:.3f} с')
    print('Графики и результаты сохранены в', ROOT)


# Ниже только оформление. Все численные результаты уже получены в main().
def draw_graphs(model, ksp, hover, errors, p):
    plt.rcParams.update({'font.size': 12, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#9dafbc', 'text.color': '#122e45', 'xtick.color': '#375469', 'ytick.color': '#375469',
                         'axes.labelcolor': '#18394f', 'svg.fonttype': 'none', 'axes.axisbelow': True, 'lines.solid_capstyle': 'round'})
    B, O, G = '#155c98', '#dc5318', '#00826e'
    pages = []
    fig = ax = None

    def num(x, n=2):
        return f'{x:.{n}f}'.replace('.', ',')

    def frame(y, x='Время от начала спуска, с', wide=False):
        nonlocal fig, ax
        fig, ax = plt.subplots(figsize=(9, 4.35))
        fig.subplots_adjust(left=.116, bottom=.18, right=.967, top=.82)
        ax.grid(axis='y', color='#d9e3eb', lw=.8)
        ax.tick_params(length=3, pad=6)
        ax.set_xlabel(x, labelpad=7)
        ax.set_ylabel(y, labelpad=8)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'.replace('.', ',')))
        if not wide:
            end = 100 * ceil(max(model[-1].time, ksp[-1].time, 687) / 100)
            ax.set(xlim=(0, end), xticks=range(0, end+1, 100))

    def pair(xy):
        """Рисуем одни и те же величины для расчёта и для измерений."""
        for i, r in enumerate([model, ksp]):
            x, y = xy(r)
            l, = ax.plot(x, y, color=[B, O][i], lw=[2.9, 1.9][i], ls=[
                         '-', (0, (4, 2.4))][i], label=['Расчёт М', 'KSP'][i])
            l.set_gid(['model', 'ksp'][i])

    def finish(n, title, note):
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.014), frameon=False,
                  ncol=4, handlelength=2.6, columnspacing=1.5, fontsize=11.6)
        fig.savefig(RESULTS / f'{n}.svg')
        fig.savefig(RESULTS / f'{n}.png', dpi=215)
        plt.close(fig)
        pages.append((n, title, note))

    def xy(r, f, factor=1):
        return [p.time for p in r], [getattr(p, f) * factor for p in r]

    def err(f):
        return 'Различие кривых относительно М ' + num(errors[f], 3) + ' %.'

    # 4–5. Изменение высоты и торможение.
    frame('Высота над грунтом, км')
    pair(lambda r: xy(r, 'height', .001))
    ax.scatter([0, 687], [15, 0], s=65, marker='D', color=G, zorder=6,
               clip_on=False, label='История [3] · старт и посадка', gid='history')
    ax.set_ylim(-.7, max(20, model[0].height/900))
    finish(4, 'Высота над грунтом', err('height') + 
           ' В М высота отсчитана от сферы, в KSP — от местного грунта.')
    frame('Скорость, м/с')
    pair(lambda r: xy(r, 'side'))
    ax.set_ylim(-12, 1.08 * max(model[0].side, ksp[0].side))
    finish(5, 'Горизонтальная скорость', 'Обе скорости даны относительно поверхности. Старт общий. ' + err('side'))

    # 6. Скорость на одной и той же высоте.
    frame('Полная скорость, м/с', 'Высота над грунтом, м   ·   направление спуска →', True)
    hs = [5635, 4130, 1495, 99, 30]
    vs = [HISTORY.get(h, 0) for h in hs]
    l, = ax.plot(hs, vs, ls='none', lw=2.2, marker='D', ms=7, color=G,
                 mec='white', label='Миссия [1]', zorder=5)
    l.set_gid('history')

    def phase(r):
        pts = [p for p in r if p.height <= 6000]
        return [p.height for p in pts], [p.speed for p in pts]
    pair(phase)
    ax.set(xlim=(6000, -90), ylim=(-4, max(108, 1.10*max(phase(model)[1]))))
    for h, v in zip(hs[:3], vs[:3]):
        ax.annotate(f'{h} м  ·  {v}', (h, v), xytext=(5, 20 if h == 5635 else 13), textcoords='offset points',
                    ha='left' if h > 5000 else 'center', color=G, fontsize=11, gid=f'l{h}_history')
    ins = ax.inset_axes([.09, .12, .34, .36])
    for r, c, style in [(model, B, '-'), (ksp, O, '--')]:
        x, y = phase(r)
        ins.plot(x, y, color=c, lw=2, ls=style, gid='zoom_' + ('model' if c == B else 'ksp'))
    ins.plot(hs[-2:], vs[-2:], 'D', color=G, ms=5, gid='zoom_history')
    ins.tick_params(labelsize=9)
    ins.set(xlim=(105, 0), ylim=(-.25, 5),
            xticks=[99, 60, 30, 0], yticks=[0, 1.5, 3, 4.5], yticklabels=['0', '1,5', '3', '4,5'])
    ins.set_title('Последние 100 м', fontsize=10)
    finish(6, 'Скорость на контрольных высотах',
           'Ромбы — оценки Liu и соавт. Между историческими оценками нет измеренной кривой. Вставка увеличивает заключительный участок.')


    # 7. Показываем уровень и длительность остановки.
    frame('Высота, м', 'Время от начала зависания, с', True)
    pair(lambda r: ([p.time - hover[0 if r is model else 1] for p in r],
                    [p.height for p in r]))
    ax.plot([0,13],[99,99],'D:',color=G,lw=2.5,ms=6,
            label='Миссия [1] · 99 м, ≈13 с',gid='history')
    ax.set(xlim=(-6, max(74,model[-1].time-hover[0]+3,ksp[-1].time-hover[1]+3)),ylim=(-3,max(115,p.hold+16)))
    finish(7,'Зависание и спуск к поверхности',
           'От входа в зависание до конца общей выдержки: KSP к М — ' + num(errors['hover'],3) + ' %. Для всего участка от 100 м: ' + num(errors['final']) + ' %.')

    # 8. Сдвиг событий виден лучше, чем на двух почти совпадающих линиях.
    frame('KSP − М, с', 'Высота отметки, м', True)
    labels = ['5 635','4 130','1 495','100','30','Касание']
    delta = [b.time - a.time for a,b in zip(milestones(model),milestones(ksp))]
    ax.axhline(0,color='#48616b',lw=1)
    bars = ax.bar(labels,delta,color=O,width=0.52,label='Разность времени от старта')
    for i,bar in enumerate(bars):
        bar.set_gid(f'bar{i}_ksp')
        v = bar.get_height()
        ax.annotate(num(v,2),(i,v),textcoords='offset points',xytext=(0,6 if v>=0 else - 16),
                    ha='center',color=O,gid=f't{i}_ksp')
    ax.margins(y=0.2)
    finish(8,'Когда пройдены контрольные высоты',
           'Положительное число означает, что KSP дошла до уровня позже. На финише сравниваются касание сферы и сигнал landed.')

    # 9. Масса аппарата.
    frame('Масса аппарата, кг')
    pair(lambda r: xy(r, 'mass'))
    finish(9, 'Масса аппарата', err('mass') + ' Сравниваем полные массы. Обе линии начинаются с одной и той же массы. Для накопленного расхода различие составляет ' + num(errors['used']) + ' %.')
    save_html(pages, model[0], p)


def save_html(pages, start, p):
    """Вставляем векторные графики в одну автономную страницу."""
    html = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Чанъэ-4 · Графики</title>
    <style>body{margin:auto;max-width:1060px;background:#eff4f7;color:#152f46;font:17px/1.5 Segoe UI,Arial;padding:4%}
    header{padding:1em 0}
    h1{font-size:clamp(28px,5vw,47px);margin:10px 0}
    article{background:white;border-radius:16px;margin:26px 0;padding:4%;break-inside:avoid}
    h2{font-size:clamp(18px,3vw,26px);margin:0}
    b,a{color:#006e68}
    svg{width:100%;height:auto}
    p{margin:10px 0}
    a{margin-right:15px}
    small{font-size:15px}
    button{padding:.5em 1em;color:#124c72;background:white;border:1px solid #aac3d0;border-radius:8px;cursor:pointer}
    button[aria-pressed=false]{opacity:.5}
    body.hide-model [id$=_model],body.hide-history [id$=_history],body.hide-ksp [id$=_ksp]{visibility:hidden}
    @media print{body{padding:0}
    button,a{display:none}
    article{margin:0}
    }
    </style>
    <header><b>ЧАНЪЭ-4  /  УПРАВЛЯЕМЫЙ СПУСК</b><h1>Расчёт и телеметрия KSP</h1>
    <p>Основное сравнение: KSP относительно М. М — расчёт по стартовым условиям и заданию эксперимента (99 м, 13 с). Оранжевая линия — запись KSP. Зелёные ромбы — дополнительные ориентиры миссии, в расчёт отклонений KSP от М не входят. После старта модель управляет спуском самостоятельно.</p>
    <p><a href="#f6">Скорость</a><a href="#f7">Зависание</a><a href="#f9">Масса</a></p>
    <small>Показать или скрыть основные линии на совмещённых графиках</small><p>"""
    html = html.replace('99 м, 13 с', f'{p.hold:g} м, {p.duration:g} с')
    first = (f'Общий старт · {start.height:,.2f} м  /  {start.side:.2f} м/с по горизонтали  /  '
             f'{start.up:.8f} м/с вверх  /  {start.mass:,.0f} кг').replace(',', ' ').replace('.', ',')
    html = html.replace('<p><a href="#f6">', '<p><b>' + first + '</b></p><p><a href="#f6">')
    for key, name in [('model', 'Модель М'), ('ksp', 'KSP'), ('history', 'История')]:
        html += f"""<button aria-pressed="true" onclick="this.setAttribute('aria-pressed',!document.body.classList.toggle('hide-{key}'))">{name}</button> """
    html += '</p></header>'
    for n, title, note in pages:
        svg = (RESULTS / f'{n}.svg').read_text(encoding='utf8')
        svg = svg[svg.index('<svg'):]
        # У каждого SVG свои имена элементов, иначе графики мешают друг другу.
        svg = re.sub(
            r'(id="|xlink:href="#|url\(#)([a-zA-Z0-9_]+)', lambda z: z[1] + 'fig' + str(n) + '_' + z[2], svg)
        html += f'<article id="f{n}"><h2><b>{n}  ·  </b>{title}</h2>{svg}<p>{note}</p></article>'
    html += '<footer>[1] Liu et al. (2019), DOI 10.1038/s41467-019-12278-3. [3] Wu et al. (2020), DOI 10.1007/s11432-020-3047-4.</footer></html>'
    (ROOT / 'Графики.html').write_text(html, encoding='utf8')


if __name__ == '__main__':
    main()
