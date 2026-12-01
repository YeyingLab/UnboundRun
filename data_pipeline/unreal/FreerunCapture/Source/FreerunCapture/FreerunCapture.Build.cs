using UnrealBuildTool;

public class FreerunCapture : ModuleRules
{
    public FreerunCapture(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] {
            "Core", "CoreUObject", "Engine", "InputCore", "Json", "JsonUtilities",
            "RenderCore", "RHI", "ImageWrapper", "ImageCore", "Projects", "AnimationCore", "AnimGraphRuntime"
        });
    }
}
