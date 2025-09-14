using UnityEngine;
using GaussianSplatting.Runtime;
using GaussianSplatting.Editor;

public class GaussianSplatStreamClient : MonoBehaviour
{
    private GaussianSplatRenderer renderer;
    // Start is called once before the first execution of Update after the MonoBehaviour is created
    void Start()
    {
        renderer = GetComponent<GaussianSplatRenderer>();
    }

    // Update is called once per frame
    void Update()
    {
        
    }
}
