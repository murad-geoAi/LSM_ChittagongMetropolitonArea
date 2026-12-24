"""Stage 2 (runs inside GRASS): r.watershed MFD for TCI/SPI, SFD for one drainage network candidate set."""
import os, sys
import grass.script as gs
WORK = sys.argv[1]
dem = os.path.join(WORK, 'dem_ext.tif')
gs.run_command('r.in.gdal', input=dem, output='dem', flags='o', overwrite=True, quiet=True)
gs.run_command('g.region', raster='dem', quiet=True)
print(gs.read_command('g.region', flags='p'))
gs.run_command('r.watershed', elevation='dem', accumulation='acc_mfd', tci='tci', spi='spi', memory=3000, overwrite=True, quiet=True)
gs.run_command('r.watershed', flags='s', elevation='dem', accumulation='acc_sfd', drainage='dir_sfd', memory=3000, overwrite=True, quiet=True)
for t in (100, 300, 500, 1000, 1500):
    gs.run_command('r.watershed', flags='s', elevation='dem', threshold=t, stream=f'str{t}', memory=3000, overwrite=True, quiet=True)
for m in ['acc_mfd', 'tci', 'spi', 'acc_sfd', 'dir_sfd'] + [f'str{t}' for t in (100, 300, 500, 1000, 1500)]:
    gs.run_command('r.out.gdal', input=m, output=os.path.join(WORK, m + '.tif'), format='GTiff', type='Float64', nodata=-99999, createopt='COMPRESS=LZW', flags='f', overwrite=True, quiet=True)
print('GRASS done')
