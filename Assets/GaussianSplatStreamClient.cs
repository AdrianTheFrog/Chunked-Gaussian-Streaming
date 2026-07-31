using UnityEngine;
using GaussianSplatting.Runtime;
//using GaussianSplatting.Editor;
using Unity.Collections;
using System;
using UnityEngine.UIElements;

public class GaussianSplatStreamClient : MonoBehaviour
{
    private GaussianSplatRenderer splatRenderer;
    // Start is called once before the first execution of Update after the MonoBehaviour is created
    void Start()
    {
        splatRenderer = GetComponent<GaussianSplatRenderer>();
        NativeArray<uint> plyFile = Resources.Load<TextAsset>("test").GetData<byte>().GetSubArray(582, 755320).Reinterpret<uint>(1);
        NativeArray<uint> posData = new(8210 * 3, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
        NativeArray<uint> otherData = new(8210 * 7, Allocator.Temp, NativeArrayOptions.UninitializedMemory); // 3 scale and 4 rotation probably?
        NativeArray<uint> SHData = new(8210 * 9, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
        (int texWidth, int texHeight) = GaussianSplatAsset.CalcTextureSize(8210);
        int texSize = texWidth * texHeight * 4 * 4; //4 floats w/ 4 bytes each
        //Byte[] colorArray = new byte[texSize];
        Debug.Log(texWidth);
        Debug.Log(texHeight);
        Debug.Log(texSize);
        NativeArray<byte> realColorData = new(8210 * 4 * 4, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
        //realColorData.ToArray().CopyTo(colorArray,0);
        NativeArray<GaussianSplatAsset.ChunkInfo> chunkInfo = new(0, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
        for (int x = 0; x < 8210; x++)
        {
            for (int i = x * 23; i < (x + 1) * 23; i++)
            {
                //Debug.Log(i);
            }
        }
        splatRenderer.DisposeResources();
        splatRenderer.CreateResourcesFromData(8210, posData, otherData, SHData, GaussianSplatAsset.ColorFormat.Float32x4, realColorData, chunkInfo);
        Debug.Log("hi");
    }

    // Update is called once per frame
    void Update()
    {
        
    }
}
