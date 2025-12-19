import warnings, os
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"   
os.environ["CUDA_VISIBLE_DEVICES"]="0"     # 代表用第一张卡进行训练  0：第一张卡 1：第二张卡

warnings.filterwarnings('ignore')
from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR(r'E:\PycharmProjects\RT_DETR\RTDETR-prune\ultralytics\cfg\models\rt-detr\000_slimneck-repvit.yaml')
    # model.load('') # loading pretrain weights
    model.train(data='dataset\data_prostate.yaml',
                cache=False,
                imgsz=480,
                epochs=700, 
                batch=4,
                workers=4,
                patience =50,
                device='0',
                # resume=r'runs_promise12\train\slimneck-ContextGuideFPN-repvit\weights\last.pt', # last.pt path
                project='runs_promise12/train',
                name='ex',
                )