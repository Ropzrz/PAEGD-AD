"""Derived isolated read-only scene-view trace plugin; builds on CPU only."""
import sys
from pathlib import Path
import create_runtime_probe_plugin_v2 as base

base.HEADER=base.HEADER.replace('static FString InspectTextureRuntime(UTexture2D* Texture);',
'''static FString InspectTextureRuntime(UTexture2D* Texture);
    UFUNCTION(BlueprintCallable, Category="TACO Sampling Read Only")
    static void StartDrawTrace(UTexture2D* Texture, const FString& Filename);
    UFUNCTION(BlueprintCallable, Category="TACO Sampling Read Only")
    static void StopDrawTrace();''')

extra=r'''
#include "SceneView.h"
#include "SceneViewExtension.h"
#include "Misc/FileHelper.h"
#include "HAL/FileManager.h"

class FTacoDrawTrace : public FSceneViewExtensionBase
{
public:
    FTacoDrawTrace(const FAutoRegister& AutoRegister):FSceneViewExtensionBase(AutoRegister) {}
    FTextureResource* Watched=nullptr;
    FString Filename;
    uint64 Sequence=0;
    virtual void SetupViewFamily(FSceneViewFamily& Family) override {}
    virtual void SetupView(FSceneViewFamily& Family,FSceneView& View) override {}
    virtual void BeginRenderViewFamily(FSceneViewFamily& Family) override {}
    virtual void PostRenderView_RenderThread(FRDGBuilder& GraphBuilder,FSceneView& View) override
    {
        if (!Watched) return;
        FRHITexture* Tex=Watched->GetTexture2DRHI();
        auto Row=MakeShared<FJsonObject>();
        Row->SetNumberField(TEXT("sequence"),Sequence++);
        Row->SetNumberField(TEXT("view_material_texture_mip_bias"),View.MaterialTextureMipBias);
        Row->SetNumberField(TEXT("unscaled_view_width"),View.UnscaledViewRect.Width());
        Row->SetNumberField(TEXT("unscaled_view_height"),View.UnscaledViewRect.Height());
        Row->SetNumberField(TEXT("rhi_width"),Tex ? Tex->GetSizeX():0);
        Row->SetNumberField(TEXT("rhi_height"),Tex ? Tex->GetSizeY():0);
        Row->SetNumberField(TEXT("resource_current_mips"),Watched->GetCurrentMipCount());
        Row->SetBoolField(TEXT("scene_capture"),View.bIsSceneCapture);
        Row->SetNumberField(TEXT("origin_x"),View.ViewMatrices.GetViewOrigin().X);
        Row->SetNumberField(TEXT("origin_y"),View.ViewMatrices.GetViewOrigin().Y);
        Row->SetNumberField(TEXT("origin_z"),View.ViewMatrices.GetViewOrigin().Z);
        Row->SetBoolField(TEXT("per_fragment_usage_measured"),false);
        FString Text;auto Writer=TJsonWriterFactory<TCHAR,TCondensedJsonPrintPolicy<TCHAR>>::Create(&Text);
        FJsonSerializer::Serialize(Row,Writer);Text+=TEXT("\n");
        FFileHelper::SaveStringToFile(Text,*Filename,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM,&IFileManager::Get(),FILEWRITE_Append);
    }
};
static TSharedPtr<FTacoDrawTrace,ESPMode::ThreadSafe> TacoTrace;
void USamplingRuntimeProbeLibrary::StartDrawTrace(UTexture2D* Texture,const FString& Filename)
{
    check(IsInGameThread());check(Texture);check(!TacoTrace.IsValid());
    FlushRenderingCommands();
    TacoTrace=FSceneViewExtensions::NewExtension<FTacoDrawTrace>();
    TacoTrace->Watched=Texture->GetResource();TacoTrace->Filename=Filename;
}
void USamplingRuntimeProbeLibrary::StopDrawTrace()
{
    check(IsInGameThread());FlushRenderingCommands();TacoTrace.Reset();
}
'''
base.CPP+=extra
# base.main preserves production project and creates a distinct timestamped build.
if __name__=='__main__':base.main()
