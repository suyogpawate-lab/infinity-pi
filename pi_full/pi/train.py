import argparse
from .baseline import ByteBigram

def main():
 p=argparse.ArgumentParser(description='Stream train tiny byte baseline');p.add_argument('files',nargs='+');p.add_argument('--output',default='baseline.json');a=p.parse_args()
 model=ByteBigram().train_stream(a.files);model.save(a.output);print(f'checkpoint={a.output}; states={len(model.counts)}; streaming training complete')
if __name__=='__main__':main()
