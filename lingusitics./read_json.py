import os
import json
import pandas as pd

folder = 'jsons'  # 替换为你的路径或 os.path.join(...)
all_data = []
error_files = []

for file in os.listdir(folder):
    if file.endswith('.json'):
        par_id = file.replace('.json', '')
        file_path = os.path.join(folder, file)
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = json.load(f)
            
            row = {'PAR': par_id}
            for dimension, subdict in content.items():
                row[dimension] = subdict.get('rating', None)
            all_data.append(row)

        except json.JSONDecodeError as e:
            print(f"JSONDecodeError in file: {file}")
            error_files.append(file)
        except Exception as e:
            print(f"Other error in file {file}: {e}")
            error_files.append(file)

df = pd.DataFrame(all_data)
print(f"成功读取 {len(df)} 个文件，跳过 {len(error_files)} 个异常文件。")

df.to_csv('json.csv', index=False)