from app.tool.base import BaseTool


class DrawPlanTool(BaseTool):
    name:str = "draw_architecture_plan"
    description:str = ""
    parameters: dict = {
        "type": "object",
        "properties":{
            ""
            "room_name":{
                "type" : "string",
                "description": "the name of the room you want to draw"
            },

        }
    }