from panels import *
g = grid()
def rng(lo, hi, br, d):
    st = 10.0**-d; f = lambda v: f'{v+0:,.{d}f}'.replace('-0.0', '0.0') if abs(v) < st/2 else f'{v:,.{d}f}'
    e = [lo]+list(br)+[hi]; return [f'{f(e[0] if i == 0 else round(e[i], d)+st)} - {f(e[i+1])}' for i in range(len(e)-1)]
J = lambda c, k, d=1: [round(float(v), d) for v in lc.fisher_jenks_breaks(g[c].values, k)]
B7 = ['#002673', '#0A4199', '#0F5CBF', '#1C7BE0', '#4DA3F5', '#8CCBFA', '#C4EAFC']
R7 = ['#08306B', '#1B5C9E', '#3B86BF', '#74ABD2', '#A9CDE4', '#D3E4F2', '#F7FBFF']
P = [('Elevation', 'elevation_m', J('elevation_m', 5), ['#053061', '#6BACD1', '#F7F7F7', '#E48066', '#67001F'], 1),
     ('Slope', 'slope_deg', [5, 10, 15, 20, 25], B7[:1]+B7[1:6], 1),
     ('Aspect', 'aspect_deg', None, None, 0),
     ('Curvature', 'curvature', J('curvature', 5, 2), ['#000004', '#57106E', '#BC3754', '#F98E09', '#FCFFA4'], 2),
     ('SPI', 'spi_ln', J('spi_ln', 5), ['#FFE945', '#C3B369', '#7C7B78', '#3F4E6C', '#00224D'], 1),
     ('TWI', 'twi_ln', J('twi_ln', 5), ['#543005', '#CFA256', '#F5F5F5', '#5AB2A8', '#003C30'], 1),
     ('NDVI', 'ndvi', J('ndvi', 5, 2), ['#FF4A1C', '#FFAA2B', '#FFFF33', '#70B01E', '#1A7318'], 2),
     ('Precipitation', 'precip_mm', J('precip_mm', 7), B7, 1),
     ('Drainage Density', 'drainage_density_km_km2', J('drainage_density_km_km2', 7, 2), B7, 2),
     ('Distance to River', 'dist_river_m', J('dist_river_m', 7), R7, 1),
     ('Distance to Road', 'dist_road_m', J('dist_road_m', 7), ['#FFFFCC', '#D2EDA0', '#A3D696', '#74BE94', '#549F98', '#477D94', '#3D5A80'], 1),
     ('LULC', 'lulc_code', None, None, 0), ('Soil Texture', 'soil_code', None, None, 0)]
ROWS = [3, 4, 3, 3]
pw, gx, gy = 3.50, 0.61, 0.58; ph = pw*RATIO; W = 16.5; Hh = 4*ph+3*gy+0.60
fig = plt.figure(figsize=(W*CM, Hh*CM)); k = 0
for r, n in enumerate(ROWS):
    x = (W-(n*pw+(n-1)*gx))/2; y = Hh-0.30-(r+1)*ph-r*gy
    for _ in range(n):
        ttl, c, br, col, d = P[k]; ax = fig.add_axes([x/W, y/Hh, pw/W, ph/Hh]); v = g[c].values.astype(float); A = to_grid(g.row, g.col, v)
        if c == 'aspect_deg':
            nm = ['Flat', 'North (N)', 'North-East (NE)', 'East (E)', 'South-East (SE)', 'South (S)', 'South-West (SW)', 'West (W)', 'North-West (NW)']
            col = ['#B2B2B2', '#FF0000', '#FFB347', '#A8F05A', '#38E838', '#5CF5D0', '#7FCBFF', '#8F7FD6', '#8C1A66']
            q = np.where(v < 0, 0, (np.floor(((v+22.5) % 360)/45)+1)); C = to_grid(g.row, g.col, q); lab = nm; br_ = np.arange(8)+0.5
            print('flat cells', (v < 0).sum())
        elif c in ('lulc_code', 'soil_code'):
            pal = {1: ('Water', '#6CB6F2'), 2: ('Trees', '#267300'), 4: ('Flooded Vegetation', '#98E600'), 5: ('Crops', '#A8A800'), 7: ('Built Area', '#A80000'), 8: ('Barren Land', '#FFFFBE'), 11: ('Rangeland', '#005CE6')} if c == 'lulc_code' else \
                  {4: ('Sandy Loam', '#8FD8F8'), 6: ('Loam', '#F0525F'), 7: ('Clay Loam', '#6E5AF5')}
            cd = sorted(set(v.astype(int))); assert set(cd) <= set(pal); C = to_grid(g.row, g.col, np.searchsorted(cd, v)); lab = [pal[i][0] for i in cd]; col = [pal[i][1] for i in cd]; br_ = np.arange(len(cd)-1)+0.5
        else:
            C, br_, lab = A, br, rng(np.nanmin(v), np.nanmax(v), br, d); print(ttl, lab, np.bincount(np.searchsorted(br, v), minlength=len(col))/len(v)*100//0.1/10)
        assert len(col) == len(lab) == len(br_)+1, ttl
        classed(ax, C, br_, col); panel(ax, 'abcdefghijklm'[k]+')')
        big = len(lab) <= 5; fs = 5.0 if len(lab) <= 3 else 4.7 if big else 4.1; dy = 0.043 if big else 0.036
        legend(ax, ttl, list(zip(col, lab)), 0.035, 0.045, fs, fs+0.4, dy, 0.052, dy*0.62, 0.014, edge='#555555')
        x += pw+gx; k += 1
save(fig, 'Figure_04', 450)
