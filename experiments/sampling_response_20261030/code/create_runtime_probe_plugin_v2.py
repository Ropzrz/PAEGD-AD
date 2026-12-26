"""Create/build a disposable editor plugin; production project is never edited."""
import os,sys,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');B=Path('/data/zhurunze/ue-gray-migration');sys.path.insert(0,str(R))
from review_lit_gray_adaptation import sha

HEADER=r'''#pragma once
#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "SamplingRuntimeProbeLibrary.generated.h"
class UTexture2D;
UCLASS()
class SAMPLINGRUNTIMEPROBE_API USamplingRuntimeProbeLibrary : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintCallable, Category="TACO Sampling Read Only")
    static FString InspectTextureRuntime(UTexture2D* Texture);
};
'''
CPP=r'''#include "SamplingRuntimeProbeLibrary.h"
#include "Engine/Texture2D.h"
#include "Engine/TextureLODSettings.h"
#include "DeviceProfiles/DeviceProfile.h"
#include "DeviceProfiles/DeviceProfileManager.h"
#include "TextureResource.h"
#include "TextureCompiler.h"
#include "PixelFormat.h"
#include "RenderingThread.h"
#include "RHICommandList.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"

FString USamplingRuntimeProbeLibrary::InspectTextureRuntime(UTexture2D* Texture)
{
    auto Result=MakeShared<FJsonObject>();
    auto Serialize=[&]() { FString Text; auto Writer=TJsonWriterFactory<>::Create(&Text); FJsonSerializer::Serialize(Result,Writer); return Text; };
    if (!Texture) { Result->SetStringField(TEXT("error"),TEXT("null_texture")); return Serialize(); }
    UTexture* Textures[]={Texture};
    FTextureCompilingManager::Get().FinishCompilation(MakeArrayView(Textures));
    FlushRenderingCommands();
    Result->SetStringField(TEXT("texture"),Texture->GetPathName());
    Result->SetBoolField(TEXT("srgb"),Texture->SRGB);
    Result->SetNumberField(TEXT("asset_lod_bias"),Texture->LODBias);
    Result->SetBoolField(TEXT("virtual_texturing"),Texture->IsCurrentlyVirtualTextured());
    const FTexturePlatformData* Platform=Texture->GetPlatformData();
    if (!Platform) { Result->SetStringField(TEXT("error"),TEXT("platform_data_unavailable")); return Serialize(); }
    Result->SetNumberField(TEXT("platform_mip_count"),Platform->Mips.Num());
    Result->SetNumberField(TEXT("resident_mips"),Texture->GetNumResidentMips());
    Result->SetStringField(TEXT("requested_mips_unavailable"),TEXT("UE5.5.4 UTexture2D has no public GetNumRequestedMips API; not inferred from resident count."));
    Result->SetStringField(TEXT("platform_format"),GetPixelFormatString(Platform->PixelFormat));
    UDeviceProfile* Profile=UDeviceProfileManager::Get().GetActiveProfile();
    if (!Profile) { Result->SetStringField(TEXT("error"),TEXT("active_profile_unavailable")); return Serialize(); }
    UTextureLODSettings* Settings=Profile->GetTextureLODSettings();
    const FTextureLODGroup& Group=Settings->GetTextureLODGroup(Texture->LODGroup);
    const ETextureSamplerFilter TextureFilter=Settings->GetSamplerFilter(Texture);
    const ESamplerFilter Filter=static_cast<ESamplerFilter>(TextureFilter);
    Result->SetStringField(TEXT("device_profile"),Profile->GetName());
    Result->SetStringField(TEXT("group_min_mag_filter"),Group.MinMagFilter.ToString());
    Result->SetStringField(TEXT("group_mip_filter"),Group.MipFilter.ToString());
    Result->SetNumberField(TEXT("resolved_filter_enum"),static_cast<int32>(Filter));
    Result->SetNumberField(TEXT("group_max_aniso_override"),Group.MaxAniso);
    Result->SetNumberField(TEXT("group_lod_bias"),Group.LODBias);
    const int32 EffectiveAniso=Group.MaxAniso>0 ? Group.MaxAniso : IConsoleManager::Get().FindConsoleVariable(TEXT("r.MaxAnisotropy"))->GetInt();
    const float GlobalMipBias=UTexture2D::GetGlobalMipMapLODBias();
    Result->SetNumberField(TEXT("effective_aniso_from_profile_and_cvar"),EffectiveAniso);
    Result->SetNumberField(TEXT("texture_global_sampler_mip_bias"),GlobalMipBias);
    FTextureResource* Resource=Texture->GetResource();
    if (!Resource) { Result->SetStringField(TEXT("error"),TEXT("rhi_resource_unavailable")); return Serialize(); }
    ENQUEUE_RENDER_COMMAND(ReadTacoTextureRuntime)([Result,Resource,Filter,EffectiveAniso,GlobalMipBias](FRHICommandListImmediate& RHICmdList)
    {
        Result->SetNumberField(TEXT("rhi_mip_count"),Resource->GetCurrentMipCount());
        FRHITexture* Tex=Resource->GetTexture2DRHI();
        Result->SetBoolField(TEXT("rhi_texture_valid"),Tex!=nullptr);
        if (Tex)
        {
            Result->SetNumberField(TEXT("rhi_width"),Tex->GetSizeX());
            Result->SetNumberField(TEXT("rhi_height"),Tex->GetSizeY());
            Result->SetStringField(TEXT("rhi_format"),GetPixelFormatString(Tex->GetFormat()));
            Result->SetBoolField(TEXT("rhi_srgb_flag"),EnumHasAnyFlags(Tex->GetFlags(),TexCreate_SRGB));
        }
        Result->SetBoolField(TEXT("sampler_rhi_valid"),Resource->SamplerStateRHI.IsValid());
        // Vulkan caches sampler resources by VkSamplerCreateInfo CRC. A match
        // here is an RHI object identity test, not a native Vulkan sampler query.
        FSamplerStateInitializerRHI Expected(Filter,AM_Wrap,AM_Wrap,AM_Wrap,GlobalMipBias,EffectiveAniso);
        FSamplerStateRHIRef Candidate=RHICreateSamplerState(Expected);
        Result->SetBoolField(TEXT("sampler_matches_reconstructed_rhi_object"),Resource->SamplerStateRHI.GetReference()==Candidate.GetReference());
    });
    FlushRenderingCommands();
    Result->SetBoolField(TEXT("success"),true);
    Result->SetBoolField(TEXT("assets_saved"),false);
    Result->SetBoolField(TEXT("actual_fragment_mip_usage_measured"),false);
    Result->SetStringField(TEXT("scope"),TEXT("Actual texture residency/RHI flags and profile sampler resolution; identity comparison uses Vulkan sampler cache, not vkGetSamplerState (no such query). No forcing mip residency, sampler replacement, texture update or pixel draws. Per-view automatic bias and per-fragment mip selection remain unmeasured."));
    return Serialize();
}
'''

def main():
    if '--build-worker' in sys.argv:
        folder=Path(sys.argv[-1]);creation=json.loads((folder/'creation.json').read_text())
        assert all(sha(folder/f)==h for f,h in creation['source_sha256'].items())
        cmd=['bash',str(B/'UE_5.5.4_e20acd77e6ca/Engine/Build/BatchFiles/Linux/Build.sh'),'SamplingHostEditor','Linux','Development','-Project='+str(folder/'SamplingHost.uproject'),'-WaitMutex','-NoHotReloadFromIDE','-MaxParallelActions=4']
        state={'status':'building_isolated_runtime_probe','pid':os.getpid(),'command':cmd,'creation_sha256':sha(folder/'creation.json'),'gpu_used':False}
        with (folder/'build.log').open('x') as log:
            p=subprocess.Popen(cmd,cwd=folder,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);state['child_pid']=p.pid
            (folder/'build_status.json').write_text(json.dumps(state,indent=2));code=p.wait()
        binary=folder/'Plugins/SamplingRuntimeProbe/Binaries/Linux/libUnrealEditor-SamplingRuntimeProbe.so'
        state.update(status='compiled_plugin_pending_runtime_validation' if code==0 and binary.exists() else 'failed_plugin_build_preserve_no_retry',exit_code=code,binary_sha256=sha(binary) if binary.exists() else None)
        (folder/'build_status.json').write_text(json.dumps(state,indent=2));print(state['status']);return
    folder=R/'sampling_response_branch/runtime_probe_builds'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');folder.mkdir(parents=True,exist_ok=False)
    plugin=folder/'Plugins/SamplingRuntimeProbe';source=plugin/'Source/SamplingRuntimeProbe';source.mkdir(parents=True)
    (plugin/'SamplingRuntimeProbe.uplugin').write_text(json.dumps({'FileVersion':3,'Version':1,'VersionName':'read-only-runtime-v1','FriendlyName':'TACO read-only sampling runtime probe','CanContainContent':False,'Installed':False,'Modules':[{'Name':'SamplingRuntimeProbe','Type':'Editor','LoadingPhase':'Default'}]},indent=2))
    (source/'SamplingRuntimeProbeLibrary.h').write_text(HEADER);(source/'SamplingRuntimeProbeLibrary.cpp').write_text(CPP)
    (source/'SamplingRuntimeProbe.cpp').write_text('#include "Modules/ModuleManager.h"\nIMPLEMENT_MODULE(FDefaultModuleImpl, SamplingRuntimeProbe)\n')
    (source/'SamplingRuntimeProbe.Build.cs').write_text('using UnrealBuildTool; public class SamplingRuntimeProbe : ModuleRules { public SamplingRuntimeProbe(ReadOnlyTargetRules Target):base(Target){ PCHUsage=PCHUsageMode.UseExplicitOrSharedPCHs; PublicDependencyModuleNames.AddRange(new string[]{"Core","CoreUObject","Engine"}); PrivateDependencyModuleNames.AddRange(new string[]{"RHI","RenderCore","Json","JsonUtilities"}); } }')
    host=folder/'Source/SamplingHost';host.mkdir(parents=True)
    (host/'SamplingHost.cpp').write_text('#include "Modules/ModuleManager.h"\nIMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, SamplingHost, "SamplingHost");\n')
    (host/'SamplingHost.Build.cs').write_text('using UnrealBuildTool; public class SamplingHost : ModuleRules { public SamplingHost(ReadOnlyTargetRules Target):base(Target){ PCHUsage=PCHUsageMode.UseExplicitOrSharedPCHs; PublicDependencyModuleNames.AddRange(new string[]{"Core"}); } }')
    (folder/'Source/SamplingHostEditor.Target.cs').write_text('using UnrealBuildTool; public class SamplingHostEditorTarget : TargetRules { public SamplingHostEditorTarget(TargetInfo Target):base(Target){ Type=TargetType.Editor; DefaultBuildSettings=BuildSettingsVersion.V5; IncludeOrderVersion=EngineIncludeOrderVersion.Unreal5_5; ExtraModuleNames.Add("SamplingHost"); } }')
    (folder/'SamplingHost.uproject').write_text(json.dumps({'FileVersion':3,'EngineAssociation':'5.5','Modules':[{'Name':'SamplingHost','Type':'Runtime','LoadingPhase':'Default'}],'Plugins':[{'Name':'SamplingRuntimeProbe','Enabled':True},{'Name':'PythonScriptPlugin','Enabled':True},{'Name':'EditorScriptingUtilities','Enabled':True}]},indent=2))
    files=[p for p in folder.rglob('*') if p.is_file()]
    (folder/'creation.json').write_text(json.dumps({'source_script_sha256':sha(__file__),'source_sha256':{str(p.relative_to(folder)):sha(p) for p in files},'production_project_sha256':sha(B/'Render_23d50539be4494c0/Render.uproject'),'no_production_changes':True,
        'previous_failed_build':'sampling_response_branch/runtime_probe_builds/20261029_150009_UTC',
        'compile_fixes':['TSharedRef serializes directly','Unavailable requested-mip API explicitly omitted; resident/RHI count queries retained']},indent=2))
    (R/'sampling_runtime_probe_build_latest.txt').write_text(str(folder))
    with (folder/'supervisor.log').open('x') as log:
        child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--build-worker',str(folder)],cwd=R,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'pid':child.pid,'folder':str(folder),'gpu_used':False,'detached':True}))

if __name__=='__main__':main()
