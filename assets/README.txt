深度模式本地音频资产目录说明

1. assets/sfx/{whoosh,pop,riser}/
   剪辑音效目录。为空时会自动合成无版权基础音效；
   可直接放入你自己有合法授权的 .wav/.mp3 文件覆盖，程序会自动音量归一化。

2. assets/bgm/{suspense,curious,playful}/
   分段 BGM 目录：hook+observation 用 suspense，explanation 用 curious，
   try_it+question 用 playful。为空时自动生成并缓存，也可自行替换合法音乐。

3. assets/animal_sounds/<animal>/<sound>/
   例如 assets/animal_sounds/cat/purr/ 或 assets/animal_sounds/cat/meow/。
   放入合法来源的动物原声后会优先使用；没有合适素材时宁缺毋滥，不强行乱插。
