using UnityEngine;
using UnityEngine.Networking;
using System.Collections;
using System.Text;
using Newtonsoft.Json;
using System.Net.NetworkInformation;
using Debug = UnityEngine.Debug;
using System;
using System.Collections.Generic;

public class ServerManager : MonoBehaviour
{
    public string serverUrl = "http://127.0.0.1:5000/predict";
    private const int serverPort = 5000;

    // 引用 LoadingPanel
    public GameObject loadingPanel; // Loading界面

    void Start()
    {
        // 显示加载界面
        if (loadingPanel != null)
        {
            loadingPanel.SetActive(true);
        }

        // 强制覆盖 Inspector 里可能残留的旧 URL（55666/get_strategy）。
        serverUrl = "http://127.0.0.1:5000/predict";

        // Server 由外部启动（仓库 .venv: python -m AI_algorithm.server）。
        // Unity 只发请求，不自动拉起进程。
        if (!IsPortInUse(serverPort))
        {
            Debug.LogError($"❌ Server 未在端口 {serverPort} 运行。请在仓库目录执行: .venv/Scripts/python.exe -m AI_algorithm.server");
        }
        else
        {
            Debug.Log($"✅ Server is running on port {serverPort}.");
        }
        StartCoroutine(SendRequestInit());
    }

    void OnDestroy()
    {
        // Server 由外部管理（仓库 python -m AI_algorithm.server），Unity 不负责启停。
    }

    public void StopServer()
    {
        // Server 由外部管理，Unity 不负责停止。
    }

    private List<List<int>> bestMove;
    [System.Serializable]
    public class StrategyResponse
    {
        public bool success;
        public List<List<int>> predicted_move;
    }


public bool isDataLoaded { get; private set; } = false;


    private void ParseResponse(string jsonResponse)
    {
        try
        {
            StrategyResponse response = JsonConvert.DeserializeObject<StrategyResponse>(jsonResponse);

            if (response != null && response.success)
            {
                bestMove = response.predicted_move;
                Debug.Log($"📋 Parsed strategy: {JsonConvert.SerializeObject(bestMove)}");
                isDataLoaded = true;
            }
            else
            {
                Debug.LogError("⚠️ JSON parsing returned null or success=false!");
                isDataLoaded = false;
            }
        }
        catch (System.Exception e)
        {
            Debug.LogError($"❌ JSON Parsing Error: {e.Message}");
            isDataLoaded = false;
        }
    }

    public IEnumerator StrategyRequest(List<int> A, List<int> B, Action onComplete)
    {
        isDataLoaded = false;

        var data = new { A, B };
        string json = JsonConvert.SerializeObject(data);
        byte[] bodyRaw = Encoding.UTF8.GetBytes(json);

        Debug.Log($"📤 Sending request to: {serverUrl}");
        Debug.Log($"📦 Request data: {json}");

        using (UnityWebRequest www = new UnityWebRequest(serverUrl, "POST"))
        {
            www.uploadHandler = new UploadHandlerRaw(bodyRaw);
            www.downloadHandler = new DownloadHandlerBuffer();
            www.SetRequestHeader("Content-Type", "application/json");

            yield return www.SendWebRequest();

            if (www.result != UnityWebRequest.Result.Success)
            {
                Debug.LogError($"❌ Request failed! Error: {www.error}");
                Debug.LogError($"❌ Response text: {www.downloadHandler.text}");
                Debug.LogError($"❌ HTTP Status Code: {www.responseCode}");
                isDataLoaded = false;
            }
            else
            {
                Debug.Log($"✅ Response received: {www.downloadHandler.text}");
                ParseResponse(www.downloadHandler.text);
            }
        }

        onComplete?.Invoke();  // ✅ 回调，通知数据已加载完成
    }

public List<List<int>> GetBestMove()
{
    return bestMove;
}



    IEnumerator SendRequestInit()
    {
        yield return StartCoroutine(WaitForServerToStart());



        var data = new { A = new List<int> { 1, 2, 3, 4, 5, 6 }, B = new List<int> { 4, 5, 6 } };
        string json = JsonConvert.SerializeObject(data);
        byte[] bodyRaw = Encoding.UTF8.GetBytes(json);

        Debug.Log($"📤 Sending request to: {serverUrl}");
        Debug.Log($"📦 Request data: {json}");

        using (UnityWebRequest www = new UnityWebRequest(serverUrl, "POST"))
        {
            www.uploadHandler = new UploadHandlerRaw(bodyRaw);
            www.downloadHandler = new DownloadHandlerBuffer();
            www.SetRequestHeader("Content-Type", "application/json");

            yield return www.SendWebRequest();

            // 隐藏加载界面
            if (loadingPanel != null)
            {
                loadingPanel.SetActive(false);
            }

            if (www.result != UnityWebRequest.Result.Success)
            {
                Debug.LogError($"❌ Request failed! Error: {www.error}");
                Debug.LogError($"❌ Response text: {www.downloadHandler.text}");
                Debug.LogError($"❌ HTTP Status Code: {www.responseCode}");
            }
            else
            {
                Debug.Log($"✅ Response received: {www.downloadHandler.text}");
            }
        }
    }

    private bool IsPortInUse(int port)
    {
        foreach (var endPoint in IPGlobalProperties.GetIPGlobalProperties().GetActiveTcpListeners())
        {
            if (endPoint.Port == port) return true;
        }
        return false;
    }

    private IEnumerator WaitForServerToStart()
    {
        int retries = 0;
        while (!IsPortInUse(serverPort) && retries < 30)
        {
            Debug.Log("⏳ Waiting for server to start...");
            yield return new WaitForSeconds(1);
            retries++;
        }

        if (retries >= 30)
        {
            Debug.LogError("❌ Server failed to start in time.");
        }
        else
        {
            Debug.Log("✅ Server is up and running.");
        }
    }
}
