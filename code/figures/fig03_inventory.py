from flow import *
W, Hh = 14.5, 9.15; f, a = canvas(W, Hh); x, w, h = 0.1, 5.0, 0.95; xr, wr = 7.0, 7.4
S = [('Regional Compilation\n(1,051 records)', NAVY), ('Records inside Study Area\n(162)', GREEN), ('Unique Locations\n(155)', GREEN), ('Landslide Cells of 30 m\n(151)', GREEN), ('Documented Landslides\n(119)', NAVY)]
Y = [0.1, 1.95, 3.8, 5.65, 8.05]; c = x+w/2
for (t, k), y in zip(S, Y): box(a, x, y, w, h, t, k, 8.5)
for i in range(4): arrow(a, (c, Y[i]+h), (c, Y[i+1]))
E = [('Outside the study area (889 excluded)', 0), ('Same position within 1 m (7 excluded)', 1), ('Sharing a 30 m cell (4 excluded)', 2)]
for t, i in E:
    m = (Y[i]+h+Y[i+1])/2; box(a, xr, m-0.32, wr, 0.64, t, OLIVE, 8.5); arrow(a, (c, m), (xr, m))
ys = Y[3]+h/2; box(a, xr, ys-0.32, wr, 0.64, 'All 151 kept for the sensitivity analysis', TEAL, 8.5); arrow(a, (x+w, ys), (xr, ys))
m = (Y[3]+h+Y[4])/2; y1, y2 = m-0.42, m+0.42; xb = xr-0.75; line(a, (c, m), (xb, m)); line(a, (xb, y1), (xb, y2))
for yy, t in ((y1, 'NASA records, accuracy 1–25 km (16 excluded)'), (y2, 'No attributes, rounded position (16 excluded)')): box(a, xr, yy-0.32, wr, 0.64, t, PURPLE, 8.5); arrow(a, (xb, yy), (xr, yy))
save(f, 'Figure_03')
