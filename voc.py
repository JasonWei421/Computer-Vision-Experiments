"""Portable VOC XML conversion; excludes difficult objects by default."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
VOC_CLASSES=('aeroplane','bicycle','bird','boat','bottle','bus','car','cat','chair','cow','diningtable','dog','horse','motorbike','person','pottedplant','sheep','sofa','train','tvmonitor')
def convert(xml_path,include_difficult=False):
    root=ET.parse(xml_path).getroot();w=float(root.findtext('size/width'));h=float(root.findtext('size/height'))
    if w<=0 or h<=0:raise ValueError('Invalid image size')
    rows=[]
    for obj in root.findall('object'):
        if not include_difficult and obj.findtext('difficult','0')=='1':continue
        label=obj.findtext('name')
        if label not in VOC_CLASSES:raise ValueError('Unknown VOC class: '+str(label))
        box=obj.find('bndbox');x1=max(0.,float(box.findtext('xmin'))-1);y1=max(0.,float(box.findtext('ymin'))-1);x2=min(w,float(box.findtext('xmax')));y2=min(h,float(box.findtext('ymax')))
        if x2<=x1 or y2<=y1:raise ValueError('Degenerate box')
        rows.append(f'{VOC_CLASSES.index(label)} {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('xml',type=Path);a=p.parse_args();print('\n'.join(convert(a.xml)))
