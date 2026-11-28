// 배치 모드 캡처: BlazePose 장면에서 CSV 동작을 프레임마다 캐릭터에 입히고 카메라 화면을 PNG로 저장한다.
// 수업 코드(BlazeDataExtraction, BlazePoseDataFile)의 함수를 그대로 호출하고, 수업 코드는 고치지 않는다.
// 사용법:
//   Unity.exe -batchmode -projectPath <이 프로젝트> -executeMethod MotionCapture.Run -quit
//     -captureCsv <CSV 파일 경로> -captureOut <PNG 저장 폴더>
//     [-captureFrames 0-449] [-captureSize 1280x720]
//     [-captureCamPos x,y,z -captureCamLook x,y,z]   (없으면 장면의 Main Camera 그대로)
//     [-captureNoSmooth]   (수업 코드가 불러올 때 하는 이동평균을 건너뛴다)
using System;
using System.IO;
using System.Reflection;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class MotionCapture
{
    static string Arg(string name, string fallback = null)
    {
        string[] a = Environment.GetCommandLineArgs();
        int i = Array.IndexOf(a, name);
        return i >= 0 && i + 1 < a.Length ? a[i + 1] : fallback;
    }

    static Vector3 Vec(string s)
    {
        string[] p = s.Split(',');
        return new Vector3(float.Parse(p[0]), float.Parse(p[1]), float.Parse(p[2]));
    }

    public static void Run()
    {
        string csv = Arg("-captureCsv");
        string outDir = Arg("-captureOut");
        if (csv == null || outDir == null || !File.Exists(csv))
            throw new ArgumentException($"-captureCsv (존재하는 파일)와 -captureOut 이 필요합니다. csv={csv}");
        Directory.CreateDirectory(outDir);

        EditorSceneManager.OpenScene("Assets/Scenes/BlazePose.unity");
        var ext = UnityEngine.Object.FindFirstObjectByType<BlazeDataExtraction>();
        if (ext == null || ext.Character == null) throw new Exception("BlazeDataExtraction 또는 Character 를 찾지 못했습니다.");

        // Play 모드에서 Setup()/인스펙터 버튼이 하던 일을 그대로 한다
        var data = ScriptableObject.CreateInstance<BlazePoseDataFile>();
        // 폴더 안의 CSV 목록을 채우는 함수가 private 이라 리플렉션으로 호출한다. 검색 패턴에 파일 이름을 넣어 이 파일 하나만 고른다
        var load = typeof(BlazePoseDataFile).GetMethod("LoadCSVDirectory", BindingFlags.NonPublic | BindingFlags.Instance);
        bool ok = (bool)load.Invoke(data, new object[] { Path.GetDirectoryName(csv), Path.GetFileName(csv) });
        if (!ok) throw new Exception("CSV 를 찾지 못했습니다: " + csv);
        data.ImportCSVData(0, 1.0f);   // 수업 코드의 이동평균도 여기서 그대로 적용된다
        if (Array.IndexOf(Environment.GetCommandLineArgs(), "-captureNoSmooth") >= 0)
        {
            // 수업 코드의 앞뒤 2프레임 이동평균을 건너뛰고 CSV 좌표를 그대로 쓴다 (한 프레임짜리 오류가 흐려지지 않게)
            string[] lines = File.ReadAllLines(csv);
            foreach (var key in new System.Collections.Generic.List<int>(data.frameDict.Keys))
                for (int j = 0; j < 33; j++)
                {
                    string[] v = lines[1 + key * 33 + j].Split(',');
                    data.frameDict[key][j] = new Vector3(float.Parse(v[2]), float.Parse(v[3]), float.Parse(v[4]));
                }
        }
        ext._BlazeMotionData = data;

        ext.skel_build_bp = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
        Animator anim = ext.Character.GetComponentInChildren<Animator>();
        if (anim != null && anim.isHuman) ext.skel_build_bp.BuildHumanoidMapping(ext.Character, anim);
        else ext.skel_build_bp.BuildMapping(ext.Character);

        string[] sz = Arg("-captureSize", "1280x720").Split('x');
        int w = int.Parse(sz[0]), h = int.Parse(sz[1]);
        string[] fr = Arg("-captureFrames", $"0-{data.frameDict.Count - 1}").Split('-');
        int f0 = int.Parse(fr[0]), f1 = Math.Min(int.Parse(fr[1]), data.frameDict.Count - 1);

        Camera cam = Camera.main;
        if (Arg("-captureCamPos") != null)
        {
            cam.transform.position = Vec(Arg("-captureCamPos"));
            cam.transform.LookAt(Vec(Arg("-captureCamLook", "0,4,0")));
        }
        // 배치 모드에서 cam.Render()만 부르면 메시 스키닝이 다시 계산되지 않아 몸이 뼈를 따라오지 않는다
        foreach (var smr in ext.Character.GetComponentsInChildren<SkinnedMeshRenderer>())
        {
            smr.forceMatrixRecalculationPerRender = true;
            smr.updateWhenOffscreen = true;
        }
        var rt = new RenderTexture(w, h, 24);
        var tex = new Texture2D(w, h, TextureFormat.RGB24, false);
        cam.targetTexture = rt;

        for (int f = f0; f <= f1; f++)
        {
            ext.UpdateBlazePose(ext.skel_build_bp, data.frameDict[f].ToArray());
            cam.Render();
            RenderTexture.active = rt;
            tex.ReadPixels(new Rect(0, 0, w, h), 0, 0);
            tex.Apply();
            File.WriteAllBytes(Path.Combine(outDir, $"frame_{f:D4}.png"), tex.EncodeToPNG());
        }
        RenderTexture.active = null;
        cam.targetTexture = null;
        Debug.Log($"[MotionCapture] saved frames {f0}-{f1} of {csv} -> {outDir}");
    }
}
