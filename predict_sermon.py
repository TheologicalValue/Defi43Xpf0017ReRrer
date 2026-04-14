import os
import sys
import joblib
from collections import Counter
from kiwipiepy import Kiwi

def load_model(model_path):
    if not os.path.exists(model_path):
        print(f"[오류] 모델 파일을 찾을 수 없습니다: {model_path}")
        print("먼저 train_classifier.py 를 실행하여 학습을 완료해주세요.")
        sys.exit(1)
        
    print("-> 학습된 분류기 모델 로딩 중...")
    data = joblib.load(model_path)
    return data['pipeline'], data['groups']

def tokenize_sermon(filepath, kiwi, stop_words):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
    except UnicodeDecodeError:
        with open(filepath, 'r', encoding='cp949') as f:
            text = f.read()
            
    if not text.strip():
        return {}
        
    print("-> 텍스트 형태소 변환 중...")
    tokens = kiwi.tokenize(text)
    word_list = []
    
    for token in tokens:
        if token.tag in ['NNG', 'NNP', 'NP', 'MAG']:
            word_list.append(token.form)
        elif token.tag in ['VV', 'VA']:
            word = token.form + '다'
            word_list.append(word)

    word_list = [w for w in word_list if len(w) > 1 and w not in stop_words]
    word_counts = Counter(word_list)
    return dict(word_counts)

def main():
    if len(sys.argv) < 2:
        print("사용법: python predict_sermon.py [테스트할_설교텍스트_파일경로]")
        print("예시: python predict_sermon.py 대조군/분석예시파일.txt")
        sys.exit(1)
        
    target_file = sys.argv[1]
    if not os.path.exists(target_file):
        print(f"[오류] 입력하신 텍스트 파일을 찾을 수 없습니다: {target_file}")
        sys.exit(1)
        
    base_dir = r"d:\projt\lab\sermon_vector"
    model_path = os.path.join(base_dir, "머신러닝분류기", "sermon_classifier_model.pkl")
    
    pipeline, groups = load_model(model_path)
    kiwi = Kiwi()
    stop_words = {'하다', '있다', '없다', '되다', '이다', '같다', '그렇다', '돼다', '않다', '나다', '오다', '가다', '보다', '주다'}
    
    sermon_dict = tokenize_sermon(target_file, kiwi, stop_words)
    if not sermon_dict:
        print("[경고] 추출된 유효한 텍스트/단어가 없습니다.")
        sys.exit(1)
        
    # 모델에 예측 의뢰
    # pipeline.predict()는 입력으로 list of dicts(or dataframes)를 받음
    X_input = [sermon_dict]
    
    # 클래스 예측과 확률 계산
    pred_idx = pipeline.predict(X_input)[0]
    probabilities = pipeline.predict_proba(X_input)[0]
    
    predicted_group = groups[pred_idx]
    confidence = probabilities[pred_idx] * 100
    
    print("\n==================================================")
    print("              설교 텍스트 분류 결과                ")
    print("==================================================")
    print(f" 파일명: {os.path.basename(target_file)}")
    print(f" 판독 결과: 이 설교는 [ {predicted_group} ] 일 확률이 높습니다.")
    print(f" 확신도(Confidence): {confidence:.2f}%")
    print("--------------------------------------------------")
    print(" 각 그룹별 판단 확률:")
    for grp, prob in zip(groups, probabilities):
        print(f"  - {grp}: {prob*100:.2f}%")
    print("==================================================\n")

if __name__ == "__main__":
    main()
