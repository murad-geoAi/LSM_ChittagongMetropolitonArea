from flow import *
W, Hh = 16.0, 18.55; f, a = canvas(W, Hh); C = W/2
def head(y, t, w=5.6, h=0.68): box(a, C-w/2, y, w, h, t, NAVY, 9); return y+h
def fan(y, items, col, h, gap=0.28, x0=0.15, x1=W-0.15, fs=8, wts=None):
    """bus line, one arrow per box, then a collecting line below the boxes"""
    n = len(items); wts = wts or [1]*n; u = (x1-x0-gap*(n-1))/sum(wts); x = x0; cs = []
    line(a, (C, y), (C, y+0.18)); yb = y+0.18; yt = yb+0.36
    for t, k in zip(items, wts): box(a, x, yt, u*k, h, t, col, fs); cs.append(x+u*k/2); x += u*k+gap
    line(a, (cs[0], yb), (cs[-1], yb)); [arrow(a, (c, yb), (c, yt)) for c in cs]; return yt+h, cs
def collect(y, cs, last=False):
    if last: return
    line(a, (cs[0], y+0.10), (cs[-1], y+0.10)); arrow(a, (C, y+0.10), (C, y+0.42)); return y+0.42
# data collection
y = head(0.08, 'Data Collection', 4.2); line(a, (C, y), (C, y+0.18)); yb = y+0.18; yt = yb+0.36
xl, wl = 0.15, 9.1; xr, wr = 9.75, 6.1; hr = (wr-0.28)/2
c1, c2, c3 = xl+wl/2, xr+hr/2, xr+wr-hr/2; line(a, (c1, yb), (c3, yb)); [arrow(a, (c, yb), (c, yt)) for c in (c1, c2, c3)]
box(a, xl, yt, wl, 0.62, 'Landslide Conditioning Factors', DGREEN, 8.5)
R = [['Elevation', 'Slope', 'Aspect', 'Curvature', 'Precipitation'], ['Distance to Road', 'Soil Texture', 'TWI', 'Distance to River'], ['NDVI', 'LULC', 'SPI', 'Drainage Density', 'TRI']]
yy = yt+0.72
for r in R:
    wt = [len(t)+4 for t in r]; u = (wl-0.1*(len(r)-1))/sum(wt); x = xl
    for t, k in zip(r, wt): box(a, x, yy, u*k, 0.5, t, GREEN, 7.5); x += u*k+0.1
    yy += 0.6
yy -= 0.1; hb = yy-yt
box(a, xr, yt, hr, hb, 'Landslide\nInventory\n\n1,051 records', GREEN); box(a, xr+hr+0.28, yt, hr, hb, 'Non-landslide\nPoints\n\n20 draws of 151', GREEN)
y = collect(yy, [c1, c3])
y = head(y, 'Data Pre-processing and Screening'); y, cs = fan(y, ['Position Check of\nRecords (119 kept)', 'Resampling to\n30 m Grid', 'VIF Screening\n(TRI removed)', 'Primary Dataset\n(270 points)'], OLIVE, 0.86); y = collect(y, cs)
y = head(y, 'Bayesian and Benchmark Models'); y, cs = fan(y, ['Bayesian Logistic\nRegression', 'Gaussian Process\nClassifier', 'L2-Regularized\nLogistic Regression', 'Random\nForest', 'Calibrated\nRandom Forest'], SLATE, 0.86, wts=[1, 1, 1.1, .85, .9]); y = collect(y, cs)
y = head(y, 'Model Validation'); y, cs = fan(y, ['Spatial Block Cross-Validation\n(2 km blocks, 500 m gap)', 'Random Cross-Validation\n(for contrast)', 'Bootstrap Confidence\nIntervals'], BLUE, 0.86); y = collect(y, cs)
y = head(y, 'Evaluation Metrics'); y, cs = fan(y, ['ROC-AUC', 'PR-AUC', 'MCC', 'FNR', 'Brier', 'Log Loss', 'ECE'], PURPLE, 0.6, 0.22); y = collect(y, cs)
y = head(y, 'Final Output (GPC)'); y, cs = fan(y, ['Susceptibility Map\nand SCAI', 'Uncertainty\nMap', 'Susceptibility Uncertainty\nBivariate Map', 'SHAP and\nPermutation Importance'], TEAL, 0.86, wts=[1, .75, 1.25, 1.2]); y = collect(y, cs)
y = head(y, 'Sensitivity Analysis'); y, cs = fan(y, ['Non-landslide\nDraws', 'Excluded\nLandslides', 'Rainfall and\nSoil Layers', 'Land Cover\nLayers', 'Road\nLayer'], MAROON, 0.86)
print('end', y, 'of', Hh); save(f, 'Figure_01')
