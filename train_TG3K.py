import warnings, os
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"    # 代表用cpu训练 不推荐！没意义！ 而且有些模块不能在cpu上跑
os.environ["CUDA_VISIBLE_DEVICES"]="0"     # 代表用第一张卡进行训练  0：第一张卡 1：第二张卡

warnings.filterwarnings('ignore')
from ultralytics import RTDETR


if __name__ == '__main__':
    model = RTDETR(r'ultralytics\cfg\models\rt-detr\baseline.yaml')
    # model.load('') # loading pretrain weights
    model.train(data='dataset\data_TG3K.yaml',
                cache=False,
                imgsz=640,
                epochs=1000, 
                batch=4,
                workers=4,
                device='0',
                patience=50,
                # resume='', # last.pt path
                project='runs_TG3K/train',
                name='baseline',
                )